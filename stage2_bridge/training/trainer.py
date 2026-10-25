"""
Trainer for Latent Action Aligner Stage 2
"""

import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from pathlib import Path
from typing import Optional
from tqdm import tqdm

# Import wandb with error handling
try:
    import wandb
    WANDB_AVAILABLE = hasattr(wandb, 'log')
except (ImportError, AttributeError):
    WANDB_AVAILABLE = False

from .losses import compute_bridge_losses, compute_metrics
from ..models import LatentActionAligner, Stage1MSRQModels


class Stage2BridgeTrainer:
    """
    Trainer for Latent Action Aligner Stage 2.

    Training flow:
        1. VLM(images, text, proprio) → multi_layer_hidden_states (frozen)
        2. Stage1_Encoder(actions_gt) → z_gt (frozen)
        3. Bridge(multi_layer_hidden_states, proprio) → z_q_pred (trainable)
        4. Stage1_Decoder(z_q_pred) → actions_pred (frozen)
        5. Loss = MSE(z_q_pred, z_gt) + λ * MAE(actions_pred, actions_gt)
    """

    def __init__(
        self,
        cfg,
        vlm_model,
        bridge_model: LatentActionAligner,
        stage1_models: Stage1MSRQModels,
        dataloader,
        device: str = "cuda",
        is_distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        dataset_statistics: dict = None,
    ):
        """
        Initialize trainer.

        Args:
            cfg: Stage2BridgeConfig
            vlm_model: InternVL3 model (frozen)
            bridge_model: LatentActionAligner
            stage1_models: Stage1MSRQModels (encoder/decoder)
            dataloader: Training dataloader
            device: Device
            is_distributed: Whether using DDP
            rank: Process rank
            world_size: Number of processes
            dataset_statistics: Dataset statistics for action denormalization at inference
        """
        self.cfg = cfg
        self.vlm = vlm_model
        self.bridge = bridge_model
        self.stage1 = stage1_models
        self.dataloader = dataloader
        self.device = device
        self.is_distributed = is_distributed
        self.rank = rank
        self.world_size = world_size
        self.is_main = (rank == 0)
        self.dataset_statistics = dataset_statistics

        # Wrap bridge with DDP if distributed
        # Use local_rank (GPU index on this node), not global rank
        if is_distributed:
            import os
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            self.device = f"cuda:{local_rank}"  # Pin to exact device

            # Move models to correct device (they may have been created on cuda:0)
            if self.stage1 is not None:
                self.stage1.to(self.device)
            if hasattr(self.vlm, "model"):
                self.vlm.model.to(self.device)

            self.bridge = DDP(
                bridge_model.to(self.device),
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )
            self.bridge_module = self.bridge.module
        else:
            self.bridge_module = self.bridge

        # Cache VLM LoRA trainable params for gradient clipping
        # and manual DDP sync (VLM can't be DDP-wrapped because
        # extract_all_layers() runs multiple forwards per sample).
        # Use vlm.model (the HF model) directly, not the InternVL3 wrapper.
        self._vlm_lora_params = [p for p in vlm_model.model.parameters() if p.requires_grad]
        if self.is_main and is_distributed:
            print(f"[DDP] Will manually sync {len(self._vlm_lora_params)} VLM LoRA params")

        # Setup optimizer: trainable bridge params + VLM LoRA params
        trainable_params = [p for p in self.bridge.parameters() if p.requires_grad]
        trainable_params += self._vlm_lora_params

        self.optimizer = AdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        # Setup scheduler
        # step = optimizer update count (not forward passes)
        # so total_steps = max_steps directly
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=cfg.learning_rate,
            total_steps=cfg.max_steps,
            pct_start=cfg.warmup_ratio,
            anneal_strategy='cos',
        )

        # Training state
        self.step = 0
        self.epoch = 0
        self.best_loss = float('inf')
        self.accum_step = 0  # For gradient accumulation

        # Create output directory
        self.run_dir = self._create_run_directory()

        # Progress bar
        self.pbar = None

        if self.is_main:
            print(f"\n[Trainer] Output directory: {self.run_dir}")
            print(f"[Trainer] Max steps: {cfg.max_steps}")
            print(f"[Trainer] Batch size per GPU: {cfg.batch_size}")
            print(f"[Trainer] Gradient accumulation steps: {cfg.gradient_accumulation_steps}")
            effective_batch = cfg.batch_size * cfg.gradient_accumulation_steps * world_size
            print(f"[Trainer] Effective batch size: {effective_batch}")
            print(f"[Trainer] Learning rate: {cfg.learning_rate}")
            print(f"[Trainer] Lambda action: {cfg.lambda_action}")
            print(f"[Trainer] Lambda cosine: {getattr(cfg, 'lambda_cosine', 0.5)}")
            print(f"[Trainer] AMP (bf16 autocast): {cfg.use_amp}")

    def _create_run_directory(self) -> Path:
        """Create run directory with timestamp (consistent across ranks)."""
        if self.is_distributed and dist.is_initialized():
            # Broadcast run_id from rank 0 so all ranks share the same directory
            if self.is_main:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                run_id = f"Bridge-Stage2--{self.cfg.dataset_name}--{timestamp}"
                if self.cfg.run_id_note:
                    run_id += f"--{self.cfg.run_id_note}"
                obj = [run_id]
            else:
                obj = [None]
            dist.broadcast_object_list(obj, src=0)
            run_id = obj[0]
        else:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            run_id = f"Bridge-Stage2--{self.cfg.dataset_name}--{timestamp}"
            if self.cfg.run_id_note:
                run_id += f"--{self.cfg.run_id_note}"

        run_dir = Path(self.cfg.output_dir) / run_id

        if self.is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
            self.cfg.save_yaml(str(run_dir / "config.yaml"))

        # Wait for rank 0 to create the directory
        if self.is_distributed and dist.is_initialized():
            dist.barrier()

        return run_dir

    def train(self):
        """Main training loop."""
        if self.is_main:
            print(f"\n{'='*60}")
            print("Starting Bridge Stage 2 Training")
            print(f"{'='*60}\n")

        self.bridge.train()
        self.vlm.model.train()  # LoRA layers need train mode for dropout
        # Stage1 is already frozen + eval from __init__ (not nn.Module)
        self.optimizer.zero_grad(set_to_none=True)  # Initialize gradients for accumulation

        # Create progress bar (only on main process)
        if self.is_main:
            self.pbar = tqdm(
                total=self.cfg.max_steps,
                desc="Training",
                ncols=120,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}',
            )
            self.pbar.update(self.step)  # Update if resuming from checkpoint

        while self.step < self.cfg.max_steps:
            self.epoch += 1

            # Update sampler epoch so shuffle pattern changes each epoch
            if self.is_distributed:
                sampler = getattr(self.dataloader, "sampler", None)
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(self.epoch)

            for batch in self.dataloader:
                if self.step >= self.cfg.max_steps:
                    break

                # Train step (may or may not do optimizer update depending on accum)
                metrics, did_update = self.train_step(batch)

                if not did_update:
                    continue

                # step counts optimizer updates, not forward passes
                self.step += 1
                metrics['step'] = self.step  # Overwrite stale value from train_step

                # Update progress bar
                if self.is_main:
                    self.pbar.update(1)

                    # Update postfix with metrics
                    if self.step % self.cfg.log_freq == 0:
                        self._log_metrics(metrics)

                # Save checkpoint
                if self.step % self.cfg.save_freq == 0 and self.is_main:
                    self._save_checkpoint()

                # Evaluate
                if self.step % self.cfg.eval_freq == 0 and self.is_main:
                    self._evaluate()

        # Close progress bar
        if self.is_main:
            self.pbar.close()

        # Final save
        if self.is_main:
            self._save_checkpoint(name="final")

            # Merge LoRA weights if requested
            if self.cfg.merge_lora_at_end:
                print("\n[LoRA] Merging LoRA weights into base model...")
                final_dir = self.run_dir / "final_merged"
                final_dir.mkdir(exist_ok=True)

                # Merge and save
                merged_model = self.vlm.model.merge_and_unload()
                merged_model.save_pretrained(final_dir / "vlm_merged")

                # Also save bridge
                torch.save(
                    self.bridge_module.state_dict(),
                    final_dir / "bridge.pt"
                )

                print(f"[LoRA] Merged model saved to {final_dir}")

            print(f"\n{'='*60}")
            print("Training Complete!")
            print(f"{'='*60}\n")

    def train_step(self, batch) -> tuple:
        """
        Single training step (forward + backward, optimizer update every accum_steps).

        Args:
            batch: Dictionary with images, task_instruction, actions, proprio
                   - images: List[List[PIL.Image]] - batch of multi-view images
                   - task_instruction: List[str] - batch of text instructions
                   - actions: Tensor (B, T, action_dim)
                   - proprio: Tensor (B, proprio_dim)

        Returns:
            Tuple of (metrics_dict, did_optimizer_update: bool)
        """
        start_time = time.time()

        # Extract batch data
        images_batch = batch['images']  # List[List[PIL.Image]]
        task_instructions = batch['task_instruction']  # List[str]
        actions_gt = batch['actions'].to(self.device)
        proprio = batch.get('proprio', torch.zeros(
            actions_gt.shape[0], self.cfg.proprio_dim, device=self.device
        )).to(self.device)

        # 1. VLM forward → multi_layer_hidden_states
        # Process each sample in the batch (InternVL3 processes one sample at a time).
        # Gradients flow into the VLM LoRA weights.

        # Extract Visual (C_R) and Text (C_text) features using token masks
        batch_C_R = []         # (25, 1, N_img, 896) for each sample
        batch_C_text = []      # Raw text tokens (variable length per sample)
        batch_text_lengths = []

        with torch.enable_grad():
            for images, text in zip(images_batch, task_instructions):
                hidden_states, token_info = self.vlm.extract_all_layers(
                    images=images,
                    text=text,
                )  # hidden_states: (25, 1, seq_len, 896)

                image_mask = token_info['image_mask'][0]  # (seq_len,)
                text_mask = token_info['text_mask'][0]    # (seq_len,)

                # Visual patches: all <IMG_CONTEXT> positions
                C_R = hidden_states[:, :, image_mask, :]              # (25, 1, N_img, 896)
                batch_C_R.append(C_R)

                # Text tokens: raw variable-length (no mean pooling)
                C_text = hidden_states[:, :, text_mask, :]            # (25, 1, N_text_i, 896)
                batch_C_text.append(C_text)
                batch_text_lengths.append(C_text.shape[2])            # N_text_i

        # Stack visual (same size across samples)
        multi_layer_hidden_states = torch.cat(batch_C_R, dim=1)    # (25, B, N_img, 896)

        # Pad text to max length in batch, build padding mask
        max_text_len = max(batch_text_lengths)
        padded_texts = []
        text_padding_mask = []
        for C_text, tlen in zip(batch_C_text, batch_text_lengths):
            if tlen < max_text_len:
                pad = torch.zeros(
                    C_text.shape[0], 1, max_text_len - tlen, C_text.shape[3],
                    dtype=C_text.dtype, device=C_text.device,
                )
                C_text = torch.cat([C_text, pad], dim=2)
            padded_texts.append(C_text)

            mask = torch.zeros(max_text_len, dtype=torch.bool, device=self.device)
            mask[tlen:] = True
            text_padding_mask.append(mask)

        multi_layer_text = torch.cat(padded_texts, dim=1)            # (25, B, max_N_text, 896)
        text_padding_mask = torch.stack(text_padding_mask)            # (B, max_N_text)

        # 2. Stage 1 encoder (frozen) → z_gt (fp32, outside autocast)
        with torch.no_grad():
            z_gt = self.stage1.encode(actions_gt)  # (B, T, 32) fp32

        # 3-4. Bridge forward + Stage1 decode (optionally in bf16 autocast)
        if self.cfg.use_amp:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                z_q_pred, aux_info = self.bridge(
                    multi_layer_hidden_states, proprio,
                    multi_layer_text=multi_layer_text,
                    text_padding_mask=text_padding_mask,
                )
                actions_pred = self.stage1.decode_with_grad(z_q_pred)
        else:
            multi_layer_hidden_states = multi_layer_hidden_states.float()
            multi_layer_text = multi_layer_text.float()
            z_q_pred, aux_info = self.bridge(
                multi_layer_hidden_states, proprio,
                multi_layer_text=multi_layer_text,
                text_padding_mask=text_padding_mask,
            )
            actions_pred = self.stage1.decode_with_grad(z_q_pred)

        # Compute losses in fp32
        losses = compute_bridge_losses(
            z_q_pred.float(), z_gt.float(),
            actions_pred.float(), actions_gt.float(),
            lambda_action=self.cfg.lambda_action,
            lambda_cosine=getattr(self.cfg, 'lambda_cosine', 0.5),
        )

        # Scale loss for gradient accumulation
        accum_steps = self.cfg.gradient_accumulation_steps
        scaled_loss = losses['total_loss'] / accum_steps

        # Backward (accumulate gradients)
        # In DDP, backward() triggers all-reduce by default. Skip it on
        # intermediate accumulation steps to avoid redundant communication.
        self.accum_step += 1
        is_last_accum = (self.accum_step >= accum_steps)

        if self.is_distributed and not is_last_accum:
            with self.bridge.no_sync():
                scaled_loss.backward()
        else:
            scaled_loss.backward()

        # Only update weights after accumulating enough gradients
        did_update = False
        if is_last_accum:
            # Sync VLM LoRA gradients across GPUs (not DDP-wrapped)
            if self.is_distributed:
                self._sync_vlm_lora_grads()

            # Gradient clipping (bridge + VLM LoRA)
            trainable_params = [p for p in self.bridge.parameters() if p.requires_grad] + \
                               [p for p in self._vlm_lora_params if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(
                trainable_params, self.cfg.max_grad_norm
            )

            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.accum_step = 0
            did_update = True

        # Compute metrics (in fp32)
        step_metrics = compute_metrics(
            z_q_pred.float(), z_gt.float(),
            actions_pred.float(), actions_gt.float(),
        )

        # Timing
        step_time = time.time() - start_time

        # Aggregate metrics
        metrics = {
            'step': self.step,
            'epoch': self.epoch,
            'loss/total': losses['total_loss'].item(),
            'metrics/z_q_mae': step_metrics['z_q_mae'],
            'metrics/action_mae': step_metrics['action_mae'],
            'lr': self.scheduler.get_last_lr()[0],
            'time/step': step_time,
            'loss/mse': losses['loss_mse'].item(),
            'loss/cosine': losses['loss_cosine'].item(),
            'loss/action': losses['loss_action'].item(),
        }

        # Add layer weights
        layer_weights = aux_info.get('layer_weights')
        if layer_weights is not None:
            weights_softmax = torch.softmax(layer_weights, dim=0)
            for i, w in enumerate(weights_softmax[:5]):  # Log first 5 layers
                metrics[f'layer_weights/layer_{i}'] = w.item()

        return metrics, did_update

    def _sync_vlm_lora_grads(self):
        """
        All-reduce VLM LoRA gradients across GPUs in fp32.

        Handles:
        - None grads: creates zero grad so optimizer updates on ALL ranks consistently
        - All-reduce in fp32 for numerical stability (bf16 NCCL can lose precision)
        - Groups params by device to avoid cross-device cat
        """
        if not self._vlm_lora_params:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return

        from collections import defaultdict

        ws = dist.get_world_size()

        # Group by device to avoid cross-device cat
        buckets = defaultdict(list)
        for p in self._vlm_lora_params:
            buckets[p.device].append(p)

        for dev, params in buckets.items():
            if dev.type != "cuda":
                raise RuntimeError(
                    f"LoRA params on non-CUDA device: {dev}. "
                    "All LoRA params must be on CUDA for NCCL all-reduce."
                )

            flat_views = []
            meta = []  # (param, numel)

            for p in params:
                if p.grad is None:
                    # Create zero grad so optimizer updates this param on all ranks
                    p.grad = torch.zeros_like(p, dtype=p.dtype, device=p.device)

                # Upcast to fp32 for stable all-reduce
                g = p.grad.detach().to(device=dev, dtype=torch.float32).contiguous().view(-1)
                flat_views.append(g)
                meta.append((p, g.numel()))

            flat = torch.cat(flat_views, dim=0)
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(ws)

            # Write back to ALL params
            offset = 0
            for p, n in meta:
                chunk = flat[offset:offset + n].view_as(p.data).to(p.grad.dtype)
                offset += n
                p.grad.copy_(chunk)

    def _log_metrics(self, metrics: dict):
        """Log metrics to progress bar and wandb."""
        # Update progress bar postfix
        if self.pbar is not None:
            self.pbar.set_postfix({
                'epoch': self.epoch,
                'loss': f"{metrics['loss/total']:.4f}",
                'mse': f"{metrics['loss/mse']:.4f}",
                'cos': f"{metrics['loss/cosine']:.4f}",
                'act': f"{metrics['loss/action']:.4f}",
                'a_mae': f"{metrics['metrics/action_mae']:.4f}",
                'lr': f"{metrics['lr']:.2e}",
            })

        # Wandb
        if self.cfg.use_wandb and WANDB_AVAILABLE:
            wandb.log(metrics, step=self.step)

    def _save_checkpoint(self, name: Optional[str] = None):
        """Save checkpoint."""
        import json

        if name is None:
            name = f"checkpoint-{self.step}"

        checkpoint_dir = self.run_dir / name
        checkpoint_dir.mkdir(exist_ok=True)

        # Save bridge model
        torch.save(
            self.bridge_module.state_dict(),
            checkpoint_dir / "bridge.pt"
        )

        # Save VLM LoRA weights
        self.vlm.model.save_pretrained(checkpoint_dir / "vlm_lora")

        # Save config for inference
        config_dict = {
            "vlm_type": self.cfg.vlm_type,
            "vlm_model_name": self.cfg.vlm_model_name,
            "vlm_dim": self.cfg.vlm_dim,
            "code_dim": self.cfg.code_dim,
            "action_horizon": self.cfg.action_horizon,
            "num_patches": self.cfg.num_patches,
            "num_vlm_layers": self.cfg.num_vlm_layers,
            "proprio_dim": self.cfg.proprio_dim,
            "num_heads": self.cfg.num_heads,
            "dropout": self.cfg.dropout,
            "num_text_queries": self.cfg.num_text_queries,
            "lora_rank": self.cfg.lora_rank,
            "num_levels": self.cfg.num_levels,
            "num_codes": self.cfg.num_prototypes,
            "action_dim": self.cfg.action_dim,
            "attn_implementation": self.cfg.attn_implementation,
        }
        with open(checkpoint_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)

        # Save optimizer and scheduler
        torch.save(
            self.optimizer.state_dict(),
            checkpoint_dir / "optimizer.pt"
        )
        torch.save(
            self.scheduler.state_dict(),
            checkpoint_dir / "scheduler.pt"
        )

        # Save training state
        torch.save(
            {
                'step': self.step,
                'epoch': self.epoch,
                'best_loss': self.best_loss,
            },
            checkpoint_dir / "training_state.pt"
        )

        # Save dataset statistics for action denormalization at inference
        if self.dataset_statistics is not None:
            import numpy as np
            stats_to_save = {}
            for ds_name, stats in self.dataset_statistics.items():
                stats_to_save[ds_name] = {}
                for section in ["action", "proprio"]:
                    if section in stats:
                        stats_to_save[ds_name][section] = {
                            k: v.tolist() if isinstance(v, np.ndarray) else v
                            for k, v in stats[section].items()
                        }
                for k in ["num_transitions", "num_trajectories"]:
                    if k in stats:
                        v = stats[k]
                        stats_to_save[ds_name][k] = v.item() if isinstance(v, np.ndarray) else v
            with open(checkpoint_dir / "dataset_statistics.json", "w") as f:
                json.dump(stats_to_save, f, indent=2)

        # Print above progress bar
        if self.pbar is not None:
            self.pbar.write(f"[Checkpoint] Saved to {checkpoint_dir}")
        else:
            print(f"[Checkpoint] Saved to {checkpoint_dir}")

    def _evaluate(self):
        """Evaluation (placeholder for now)."""
        # TODO: Implement proper evaluation
        pass

    def load_pretrained(self, checkpoint_dir: str):
        """Load pretrained bridge+LoRA weights for finetuning (no optimizer/scheduler/step)."""
        checkpoint_dir = Path(checkpoint_dir)

        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")

        msg = f"\n[Trainer] Loading pretrained weights from {checkpoint_dir}"
        if self.pbar is not None:
            self.pbar.write(msg)
        else:
            print(msg)

        # Load bridge weights
        self.bridge_module.load_state_dict(
            torch.load(checkpoint_dir / "bridge.pt", map_location=self.device),
            strict=False,
        )

        # Load VLM LoRA weights if available
        lora_dir = checkpoint_dir / "vlm_lora"
        if lora_dir.exists() and (lora_dir / "adapter_config.json").exists():
            from peft import set_peft_model_state_dict
            import safetensors.torch
            adapter_file = lora_dir / "adapter_model.safetensors"
            if adapter_file.exists():
                adapter_state = safetensors.torch.load_file(str(adapter_file), device=str(self.device))
            else:
                adapter_file = lora_dir / "adapter_model.bin"
                adapter_state = torch.load(adapter_file, map_location=self.device)
            set_peft_model_state_dict(self.vlm.model, adapter_state)
            msg = f"[Trainer] Loaded VLM LoRA weights from {lora_dir}"
            if self.pbar is not None:
                self.pbar.write(msg)
            else:
                print(msg)

        msg = f"[Trainer] Pretrained weights loaded (optimizer/scheduler/step start fresh)"
        if self.pbar is not None:
            self.pbar.write(msg)
        else:
            print(msg)

    def load_checkpoint(self, checkpoint_dir: str):
        """Load checkpoint to resume training."""
        checkpoint_dir = Path(checkpoint_dir)

        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")

        msg = f"\n[Trainer] Loading checkpoint from {checkpoint_dir}"
        if self.pbar is not None:
            self.pbar.write(msg)
        else:
            print(msg)

        # Load bridge
        self.bridge_module.load_state_dict(
            torch.load(checkpoint_dir / "bridge.pt", map_location=self.device)
        )

        # Load VLM LoRA weights if available
        lora_dir = checkpoint_dir / "vlm_lora"
        if lora_dir.exists() and (lora_dir / "adapter_config.json").exists():
            from peft import set_peft_model_state_dict
            import safetensors.torch
            adapter_file = lora_dir / "adapter_model.safetensors"
            if adapter_file.exists():
                adapter_state = safetensors.torch.load_file(str(adapter_file), device=str(self.device))
            else:
                adapter_file = lora_dir / "adapter_model.bin"
                adapter_state = torch.load(adapter_file, map_location=self.device)
            set_peft_model_state_dict(self.vlm.model, adapter_state)
            msg = f"[Trainer] Loaded VLM LoRA weights from {lora_dir}"
            if self.pbar is not None:
                self.pbar.write(msg)
            else:
                print(msg)

        # Load optimizer
        self.optimizer.load_state_dict(
            torch.load(checkpoint_dir / "optimizer.pt", map_location=self.device)
        )

        # Load scheduler
        self.scheduler.load_state_dict(
            torch.load(checkpoint_dir / "scheduler.pt", map_location=self.device)
        )

        # Load training state
        state = torch.load(checkpoint_dir / "training_state.pt", map_location=self.device)
        self.step = state['step']
        self.epoch = state['epoch']
        self.best_loss = state['best_loss']

        msg = f"[Trainer] Resumed from step {self.step}"
        if self.pbar is not None:
            self.pbar.write(msg)
        else:
            print(msg)

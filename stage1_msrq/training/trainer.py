"""
Trainer for Stage 1 MSRQ Training

Checkpoint format matches ablation1_quantization.py exactly:
- best.pt:  model.state_dict() (keys: encoder.*, quantizer.*, decoder.*)
- final.pt: model.state_dict()
- checkpoint-N.pt: {'model': state_dict, 'optimizer': state_dict, 'step': int}
- config.json: training configuration

This ensures compatibility with:
- test_ablation1_models.py (validation)
- stage2_bridge/models/stage1_interface.py (Stage 2 loading)
"""

import json
import math
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from .losses import compute_stage1_losses


class _CombinedModel(nn.Module):
    """
    Combined Encoder + Quantizer + Decoder model.

    Matches Ablation1Model state_dict format exactly so that checkpoints
    are compatible with test_ablation1_models.py and stage1_interface.py.

    State dict keys: encoder.*, quantizer.*, decoder.*
    """

    def __init__(self, encoder: nn.Module, quantizer: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.quantizer = quantizer
        self.decoder = decoder

    def forward(self, actions: torch.Tensor, return_metrics: bool = False):
        z_e = self.encoder(actions)
        q_output = self.quantizer(z_e)
        actions_pred = self.decoder(q_output.z_q)

        result = {
            'actions_pred': actions_pred,
            'z_e': z_e,
            'z_q': q_output.z_q,
            'quantizer_output': q_output,
        }

        if return_metrics:
            result['metrics'] = self.quantizer.compute_metrics(q_output)

        return result


class Stage1Trainer:
    """Trainer for Stage 1 MSRQ action tokenizer."""

    def __init__(
        self,
        cfg,
        encoder: nn.Module,
        decoder: nn.Module,
        quantizer: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        is_distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.cfg = cfg
        self.dataloader = dataloader
        self.device = device
        self.is_distributed = is_distributed
        self.rank = rank
        self.world_size = world_size
        self.is_main = (rank == 0)

        # Combine into single model (matches Ablation1Model state_dict format)
        self.model = _CombinedModel(encoder, quantizer, decoder).to(device)

        # Wrap with DDP if distributed
        if is_distributed:
            self.model = DDP(self.model, device_ids=[rank], find_unused_parameters=True)

        # Optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        # Scheduler: OneCycleLR with warmup (critical for tau=0.1)
        effective_total_steps = max(cfg.max_steps, 2)
        effective_pct_start = min(cfg.warmup_steps / effective_total_steps, 0.3)
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=cfg.learning_rate,
            total_steps=effective_total_steps,
            pct_start=effective_pct_start,
            anneal_strategy='cos',
        )

        # Output directory
        self.output_dir = Path(cfg.output_dir)
        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # W&B
        self.wandb = None
        if self.is_main and cfg.use_wandb:
            try:
                import wandb
                self.wandb = wandb
            except ImportError:
                print("WARNING: wandb not available, logging disabled")

        # Training state
        self.global_step = 0
        self.best_mae = float('inf')

    def _unwrap(self) -> _CombinedModel:
        """Unwrap DDP module."""
        return self.model.module if self.is_distributed else self.model

    def train(self):
        """Main training loop."""
        self.model.train()

        steps_per_epoch = len(self.dataloader)

        # Infinite data iterator
        def infinite_loader():
            while True:
                for batch in self.dataloader:
                    yield batch

        data_iter = infinite_loader()

        pbar = tqdm.tqdm(
            range(self.cfg.max_steps),
            desc="Training",
            disable=not self.is_main,
        )

        for step in pbar:
            batch = next(data_iter)
            loss_dict = self.train_step(batch)

            self.global_step = step + 1
            current_epoch = self.global_step / steps_per_epoch

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_dict['total_loss']:.4f}",
                'recon': f"{loss_dict['loss_recon']:.4f}",
                'entropy': f"{loss_dict['loss_entropy']:.4f}",
                'epoch': f"{current_epoch:.2f}",
            })

            # Log to W&B
            if self.is_main and self.wandb and self.global_step % self.cfg.log_freq == 0:
                log_dict = {f"train/{k}": v for k, v in loss_dict.items()}
                log_dict["train/lr"] = self.optimizer.param_groups[0]['lr']
                log_dict["train/epoch"] = current_epoch
                self.wandb.log(log_dict, step=self.global_step)

            # Evaluate
            if self.is_main and self.global_step % self.cfg.eval_freq == 0:
                metrics = self._evaluate()
                print(f"  Eval @ step {self.global_step}: MAE={metrics['mae']:.4f}, "
                      f"Top1={metrics.get('top1_utilization', 0):.1f}%")

                if metrics['mae'] < self.best_mae:
                    self.best_mae = metrics['mae']
                    self._save_best()
                    print(f"  Saved best model (MAE={self.best_mae:.4f})")

                if self.wandb:
                    eval_dict = {f"eval/{k}": v for k, v in metrics.items()}
                    self.wandb.log(eval_dict, step=self.global_step)

                # Back to training mode
                self.model.train()

            # Save checkpoint
            if self.is_main and self.global_step % self.cfg.save_freq == 0:
                self._save_checkpoint(self.global_step)

        # Final save
        if self.is_main:
            self._save_final()
            print(f"\nTraining complete. Best MAE: {self.best_mae:.4f}")

    def train_step(self, batch: dict) -> Dict[str, float]:
        """Single training step."""
        actions = batch['actions'].to(self.device)

        # Forward: encode -> quantize -> decode
        output = self.model(actions)

        # Compute loss
        losses = compute_stage1_losses(
            output['actions_pred'], actions, output['quantizer_output'],
        )

        # Backward
        self.optimizer.zero_grad()
        losses['total_loss'].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()

        return {k: v.item() for k, v in losses.items()}

    @torch.no_grad()
    def _evaluate(self) -> Dict[str, float]:
        """Evaluate model on training data."""
        self.model.eval()
        model = self._unwrap()

        total_mae = 0.0
        total_mse = 0.0
        total_samples = 0
        all_metrics = []

        for batch in self.dataloader:
            actions = batch['actions'].to(self.device)
            B = actions.shape[0]

            output = model(actions, return_metrics=True)
            actions_pred = output['actions_pred']

            mae = F.l1_loss(actions_pred, actions, reduction='sum').item()
            mse = F.mse_loss(actions_pred, actions, reduction='sum').item()

            total_mae += mae
            total_mse += mse
            total_samples += B * actions.shape[1] * actions.shape[2]

            if 'metrics' in output:
                all_metrics.append(output['metrics'])

        avg_mae = total_mae / total_samples
        avg_mse = total_mse / total_samples

        result = {
            'mae': avg_mae,
            'mse': avg_mse,
            'rmse': math.sqrt(avg_mse),
        }

        # Aggregate utilization metrics
        if all_metrics:
            for key in all_metrics[0].keys():
                values = [m[key] for m in all_metrics if key in m]
                if values:
                    avg_val = sum(values) / len(values)
                    if isinstance(avg_val, torch.Tensor):
                        avg_val = avg_val.item()
                    result[key] = avg_val

        for key, val in result.items():
            if isinstance(val, torch.Tensor):
                result[key] = val.item()

        return result

    def _save_best(self):
        """Save best model - matches ablation1 format: best.pt = model.state_dict()"""
        model = self._unwrap()
        torch.save(model.state_dict(), self.output_dir / 'best.pt')

    def _save_final(self):
        """Save final model - matches ablation1 format: final.pt = model.state_dict()"""
        model = self._unwrap()
        torch.save(model.state_dict(), self.output_dir / 'final.pt')

    def _save_checkpoint(self, step: int):
        """Save checkpoint - matches ablation1 format: checkpoint-N.pt = {model, optimizer, step}"""
        model = self._unwrap()
        torch.save({
            'model': model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'step': step,
        }, self.output_dir / f'checkpoint-{step}.pt')

        # Also save config.json (same as ablation1)
        config = {
            'method': 'msrq',
            'action_dim': self.cfg.action_dim,
            'action_horizon': self.cfg.action_horizon,
            'code_dim': self.cfg.code_dim,
            'hidden_dim': self.cfg.hidden_dim,
            'num_layers': self.cfg.num_layers,
            'num_codes': self.cfg.num_codes,
            'num_levels': self.cfg.num_levels,
            'batch_size': self.cfg.batch_size,
            'max_steps': self.cfg.max_steps,
            'learning_rate': self.cfg.learning_rate,
            'temperature_min': getattr(self.cfg, 'temperature_min', None),
            'temperature_max': getattr(self.cfg, 'temperature_max', None),
        }
        with open(self.output_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)

    def load_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint file."""
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        model = self._unwrap()
        model.load_state_dict(ckpt['model'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.global_step = ckpt['step']

        if self.is_main:
            print(f"Resumed from checkpoint: {checkpoint_path}")
            print(f"  Step: {self.global_step}")

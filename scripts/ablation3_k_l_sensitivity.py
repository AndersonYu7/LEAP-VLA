"""
Ablation 3: K and L Sensitivity Analysis for MSRQ
==================================================

Sweeps codebook size K and number of residual levels L to measure their
effect on reconstruction quality (MAE) and codebook utilization (entropy).

Fixed: BiCT encoder/decoder, MSRQ quantizer, LIBERO-Spatial, 10K steps.

Experiments:
  - K sweep:  K ∈ {64, 128, 256, 512}, L=4  (default)
  - L sweep:  L ∈ {1, 2, 4, 8},        K=256 (default)
  Total: 4 + 4 - 1 (shared K=256,L=4) = 7 experiments

Usage:
    # Run all 7 experiments sequentially
    python scripts/ablation3_k_l_sensitivity.py --run_all

    # Run a single configuration
    python scripts/ablation3_k_l_sensitivity.py --num_codes 64 --num_levels 4

    # Multi-GPU
    torchrun --standalone --nnodes 1 --nproc-per-node 4 \
        scripts/ablation3_k_l_sensitivity.py --run_all

    # Evaluate only
    python scripts/ablation3_k_l_sensitivity.py --eval_only \
        --experiment_dir outputs/ablation3_xxx
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset
import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from leap.models.quantizers.msrq import MSRQ


# =============================================================================
# Fixed Encoder/Decoder Architecture (BiCT)
# =============================================================================

class ActionEncoder(nn.Module):
    """BiCT Encoder: CNN (local) + Bidirectional Transformer (global)."""

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.local_encoder = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.global_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(hidden_dim, code_dim)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        B, T, _ = actions.shape
        x = actions.transpose(1, 2)
        x = self.local_encoder(x)
        x = x.transpose(1, 2)
        x = x + self.pos_embedding[:, :T, :]
        x = self.global_encoder(x)
        z_e = self.output_proj(x)
        z_e = z_e * self.scale
        return z_e


class ActionDecoder(nn.Module):
    """BiCT Decoder: Bidirectional Transformer (global) + CNN (local)."""

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.input_proj = nn.Linear(code_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.global_decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.local_decoder = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, action_dim, kernel_size=3, padding=1, padding_mode="replicate"),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        B, T, _ = z_q.shape
        x = self.input_proj(z_q)
        x = x + self.pos_embedding[:, :T, :]
        x = self.global_decoder(x)
        x = x.transpose(1, 2)
        x = self.local_decoder(x)
        actions_pred = x.transpose(1, 2)
        return actions_pred


# =============================================================================
# Combined Model
# =============================================================================

class Ablation3Model(nn.Module):
    """Encoder + MSRQ Quantizer + Decoder for K/L ablation."""

    def __init__(self, quantizer: MSRQ, action_dim: int = 7, code_dim: int = 32,
                 hidden_dim: int = 512, num_layers: int = 4, num_heads: int = 8):
        super().__init__()
        self.encoder = ActionEncoder(action_dim=action_dim, code_dim=code_dim,
                                     hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)
        self.quantizer = quantizer
        self.decoder = ActionDecoder(action_dim=action_dim, code_dim=code_dim,
                                     hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads)

    def forward(self, actions: torch.Tensor, return_metrics: bool = False) -> Dict:
        z_e = self.encoder(actions)
        q_output = self.quantizer(z_e)
        actions_pred = self.decoder(q_output.z_q)
        result = {'actions_pred': actions_pred, 'z_e': z_e, 'z_q': q_output.z_q,
                  'quantizer_output': q_output}
        if return_metrics:
            result['metrics'] = self.quantizer.compute_metrics(q_output)
        return result

    def compute_loss(self, actions: torch.Tensor, output: Dict) -> Tuple[torch.Tensor, Dict[str, float]]:
        recon_loss = F.l1_loss(output['actions_pred'], actions)
        q_output = output['quantizer_output']
        aux_loss = torch.tensor(0.0, device=recon_loss.device)
        if q_output.aux_info and 'total_loss' in q_output.aux_info:
            aux = q_output.aux_info['total_loss']
            aux_loss = aux if isinstance(aux, torch.Tensor) else torch.tensor(float(aux), device=recon_loss.device)
        total_loss = recon_loss + aux_loss
        loss_dict = {
            'total': total_loss.item(),
            'recon': recon_loss.item(),
            'aux': aux_loss.item(),
        }
        return total_loss, loss_dict


# =============================================================================
# Dataset (same as ablation1)
# =============================================================================

class CachedActionsDataset(Dataset):
    def __init__(self, cached_actions: list, action_horizon: int = 8):
        self.actions = cached_actions
        self.action_horizon = action_horizon

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        actions = self.actions[idx]
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions).float()
        T = self.action_horizon
        if actions.shape[0] > T:
            actions = actions[:T]
        elif actions.shape[0] < T:
            pad_size = T - actions.shape[0]
            last_action = actions[-1:].expand(pad_size, -1)
            actions = torch.cat([actions, last_action], dim=0)
        return {"actions": actions}


def cache_actions_from_rlds(data_root_dir: Path, dataset_name: str,
                            max_samples: int = None, world_size: int = 1, rank: int = 0) -> list:
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')

    from leap.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
    from leap.vla.datasets.rlds import make_interleaved_dataset
    from leap.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE, NUM_ACTIONS_CHUNK

    if rank == 0:
        print(f"\n[cache_actions_from_rlds] Caching actions from {dataset_name}...")

    if dataset_name in OXE_NAMED_MIXTURES:
        mixture_spec = OXE_NAMED_MIXTURES[dataset_name]
    else:
        mixture_spec = [(dataset_name, 1.0)]

    per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
        data_root_dir, mixture_spec,
        load_camera_views=("primary",), load_depth=False,
        load_proprio=False, load_language=False,
        action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
    )

    rlds_config = dict(
        traj_transform_kwargs=dict(
            window_size=1, future_action_window_size=NUM_ACTIONS_CHUNK - 1,
            skip_unlabeled=False, goal_relabeling_strategy="uniform",
        ),
        frame_transform_kwargs=dict(resize_size=(64, 64), num_parallel_calls=16),
        dataset_kwargs_list=per_dataset_kwargs,
        shuffle_buffer_size=10000, sample_weights=weights, balance_weights=True,
        traj_transform_threads=len(mixture_spec), traj_read_threads=len(mixture_spec), train=True,
    )

    dataset, dataset_length, _ = make_interleaved_dataset(**rlds_config)

    if world_size > 1:
        dataset = dataset.shard(num_shards=world_size, index=rank)
        dataset_length = dataset_length // world_size

    num_to_cache = min(max_samples, dataset_length) if max_samples else dataset_length

    cached_actions = []
    pbar = tqdm.tqdm(dataset.as_numpy_iterator(), total=num_to_cache,
                     desc=f"[Rank {rank}] Caching actions", disable=(rank != 0))
    for i, rlds_batch in enumerate(pbar):
        if i >= num_to_cache:
            break
        cached_actions.append(rlds_batch["action"].copy())

    if rank == 0:
        print(f"  Cached {len(cached_actions)} samples")

    return cached_actions


# =============================================================================
# Training
# =============================================================================

def train_model(model, dataloader, device, max_steps, warmup_steps, lr,
                eval_interval, save_interval, save_dir, is_main, is_distributed):
    model.train()
    model_unwrapped = model.module if is_distributed else model

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = OneCycleLR(
        optimizer, max_lr=lr, total_steps=max_steps,
        pct_start=min(warmup_steps / max_steps, 0.3), anneal_strategy='cos',
    )

    best_mae = float('inf')

    def infinite_loader():
        while True:
            for batch in dataloader:
                yield batch

    data_iter = infinite_loader()
    pbar = tqdm.tqdm(range(max_steps), desc="Training", disable=not is_main)

    for step in pbar:
        batch = next(data_iter)
        actions = batch['actions'].to(device)

        output = model(actions)
        loss, loss_dict = model_unwrapped.compute_loss(actions, output)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        pbar.set_postfix({'loss': f"{loss_dict['total']:.4f}", 'recon': f"{loss_dict['recon']:.4f}"})

        global_step = step + 1

        if is_main and global_step % eval_interval == 0:
            metrics = evaluate(model_unwrapped, dataloader, device)
            print(f"  Eval @ step {global_step}: MAE={metrics['mae']:.6f}")
            if metrics['mae'] < best_mae:
                best_mae = metrics['mae']
                torch.save(model_unwrapped.state_dict(), save_dir / 'best.pt')
                print(f"  -> Saved best model (MAE={best_mae:.6f})")
            model.train()

        if is_main and global_step % save_interval == 0:
            model_to_save = model.module if is_distributed else model
            torch.save({'model': model_to_save.state_dict(), 'optimizer': optimizer.state_dict(),
                        'step': global_step}, save_dir / f'checkpoint-{global_step}.pt')

    if is_main:
        model_to_save = model.module if is_distributed else model
        torch.save(model_to_save.state_dict(), save_dir / 'final.pt')

    return best_mae


@torch.no_grad()
def evaluate(model, dataloader, device) -> Dict[str, float]:
    """Quick evaluation during training (MAE only, for progress tracking)."""
    model.eval()
    total_mae = 0.0
    total_samples = 0
    for batch in dataloader:
        actions = batch['actions'].to(device)
        B = actions.shape[0]
        output = model(actions, return_metrics=False)
        total_mae += F.l1_loss(output['actions_pred'], actions, reduction='sum').item()
        total_samples += B * actions.shape[1] * actions.shape[2]
    return {'mae': total_mae / total_samples}


# =============================================================================
# Full Evaluation (same pipeline as test_ablation1_models.py)
# =============================================================================

def _apply_gripper_transform(actions: np.ndarray, dataset_name: str) -> np.ndarray:
    """Apply gripper transform to match RLDS training pipeline."""
    actions = actions.copy()
    name = dataset_name.lower()
    if 'libero' in name:
        # LIBERO: clip to [0,1] then invert (1 - x)
        gripper = actions[..., -1]
        gripper = 1 - np.clip(gripper, 0, 1)
        actions[..., -1] = gripper
    elif 'calvin' in name:
        # CALVIN: clip to [0,1], no invert
        actions[..., -1] = np.clip(actions[..., -1], 0, 1)
    return actions


def load_all_episodes(data_dir: str, dataset_name: str, max_episodes: int = None) -> List[Dict]:
    """Load all episodes from RLDS dataset as continuous trajectories."""
    import tensorflow_datasets as tfds
    from leap.vla.constants import ACTION_DIM

    print(f"\n  Loading all episodes from {dataset_name}...")
    ds = tfds.load(dataset_name, data_dir=data_dir, split="train")

    episodes = []
    for i, ep in enumerate(ds):
        if max_episodes and i >= max_episodes:
            break
        steps = list(ep['steps'])
        actions = np.array([s['action'].numpy() for s in steps])
        actions = actions[:, :ACTION_DIM]
        actions = _apply_gripper_transform(actions, dataset_name)
        instruction = steps[0]['language_instruction'].numpy().decode('utf-8') if 'language_instruction' in steps[0] else ""
        episodes.append({'actions': actions, 'instruction': instruction, 'episode_id': i})

    print(f"  Loaded {len(episodes)} episodes")
    return episodes


@torch.no_grad()
def test_continuous_episode(model, episode_actions: np.ndarray, action_horizon: int, device) -> np.ndarray:
    """Reconstruct a continuous episode (pad → chunk → encode → quantize → decode → unpad)."""
    model.eval()
    num_steps = len(episode_actions)
    action_dim = episode_actions.shape[1]

    pad_size = (action_horizon - num_steps % action_horizon) % action_horizon
    if pad_size > 0:
        actions_padded = np.concatenate([episode_actions, np.tile(episode_actions[-1:], (pad_size, 1))], axis=0)
    else:
        actions_padded = episode_actions

    num_chunks = len(actions_padded) // action_horizon
    actions_chunked = actions_padded.reshape(num_chunks, action_horizon, action_dim)
    actions_tensor = torch.tensor(actions_chunked, dtype=torch.float32, device=device)

    z_e = model.encoder(actions_tensor)
    q_output = model.quantizer(z_e)
    reconstructed = model.decoder(q_output.z_q)

    reconstructed_flat = reconstructed.cpu().numpy().reshape(-1, action_dim)
    return reconstructed_flat[:num_steps]


@torch.no_grad()
def full_evaluate(model, episodes: List[Dict], action_horizon: int, device) -> Dict[str, float]:
    """
    Full evaluation pipeline matching test_ablation1_models.py:
      1. Per-episode consecutive trajectory reconstruction (MAE, regional, per-dim)
      2. Global utilization metrics (entropy, effective count)
      3. Shuffled batch MAE (for cross-check with training eval)
    """
    model.eval()
    num_levels = model.quantizer.num_levels
    num_codes = model.quantizer.num_codes

    # --- 1. Per-episode reconstruction ---
    all_mae, all_mse = [], []
    regional_stats = {'begin': [], 'middle': [], 'end': []}
    per_dim_errors = []

    for ep in tqdm.tqdm(episodes, desc="  Evaluating episodes"):
        gt = ep['actions']
        pred = test_continuous_episode(model, gt, action_horizon, device)
        errors = np.abs(gt - pred)
        all_mae.append(np.mean(errors))
        all_mse.append(np.mean((gt - pred) ** 2))
        per_dim_errors.append(np.mean(errors, axis=0))

        n = len(gt)
        r = max(1, n // 3)
        regional_stats['begin'].append(np.mean(errors[:r]))
        regional_stats['middle'].append(np.mean(errors[r:2*r]))
        regional_stats['end'].append(np.mean(errors[2*r:]))

    result = {
        'mae': float(np.mean(all_mae)),
        'mse': float(np.mean(all_mse)),
        'rmse': float(np.sqrt(np.mean(all_mse))),
        'std_mae': float(np.std(all_mae)),
        'begin_mae': float(np.mean(regional_stats['begin'])),
        'middle_mae': float(np.mean(regional_stats['middle'])),
        'end_mae': float(np.mean(regional_stats['end'])),
        'per_dim_mae': [float(x) for x in np.mean(per_dim_errors, axis=0)],
        'num_episodes': len(episodes),
    }

    # --- 2. Global utilization metrics ---
    level_attention_sums = [np.zeros(num_codes, dtype=np.float64) for _ in range(num_levels)]
    level_top1_counts = [np.zeros(num_codes, dtype=np.float64) for _ in range(num_levels)]

    for ep in tqdm.tqdm(episodes, desc="  Computing utilization"):
        gt = ep['actions']
        action_dim = gt.shape[1]
        pad_size = (action_horizon - len(gt) % action_horizon) % action_horizon
        if pad_size > 0:
            actions_padded = np.concatenate([gt, np.tile(gt[-1:], (pad_size, 1))], axis=0)
        else:
            actions_padded = gt

        num_chunks = len(actions_padded) // action_horizon
        actions_tensor = torch.tensor(
            actions_padded.reshape(num_chunks, action_horizon, action_dim),
            dtype=torch.float32, device=device,
        )

        z_e = model.encoder(actions_tensor)
        q_output = model.quantizer(z_e)

        if q_output.attention_weights is not None:
            attn = q_output.attention_weights
            if attn.dim() == 3:
                attn = attn.unsqueeze(2)
            for level in range(attn.shape[2]):
                level_attn = attn[:, :, level, :].reshape(-1, num_codes)
                level_attention_sums[level] += level_attn.sum(dim=0).cpu().numpy()
                top1 = level_attn.argmax(dim=-1).cpu().numpy()
                for idx in top1:
                    level_top1_counts[level][idx] += 1
        elif q_output.indices is not None:
            indices = q_output.indices
            if indices.dim() == 2:
                indices = indices.unsqueeze(-1)
            for level in range(indices.shape[2]):
                level_indices = indices[:, :, level].reshape(-1).cpu().numpy()
                for idx in level_indices:
                    level_top1_counts[level][int(idx)] += 1

    all_entropy_ratio, all_effective_count, all_top1_util = [], [], []
    for level in range(num_levels):
        if np.sum(level_attention_sums[level]) > 0:
            dist_arr = level_attention_sums[level]
        elif np.sum(level_top1_counts[level]) > 0:
            dist_arr = level_top1_counts[level]
        else:
            continue

        probs = dist_arr / dist_arr.sum()
        probs_nz = probs[probs > 0]
        entropy = -np.sum(probs_nz * np.log(probs_nz))
        max_ent = np.log(num_codes)
        ent_ratio = entropy / max_ent * 100
        eff_count = np.exp(entropy)

        all_entropy_ratio.append(ent_ratio)
        all_effective_count.append(eff_count)
        result[f'level{level}_entropy_ratio'] = float(ent_ratio)
        result[f'level{level}_effective_count'] = float(eff_count)

        if np.sum(level_top1_counts[level]) > 0:
            unique = np.sum(level_top1_counts[level] > 0)
            all_top1_util.append(unique / num_codes * 100)

    if all_entropy_ratio:
        result['entropy_ratio'] = float(np.mean(all_entropy_ratio))
        result['effective_count'] = float(np.mean(all_effective_count))
    if all_top1_util:
        result['top1_utilization'] = float(np.mean(all_top1_util))

    # --- 3. Shuffled batch MAE (cross-check) ---
    all_actions = []
    for ep in episodes:
        a = ep['actions']
        pad_size = (action_horizon - len(a) % action_horizon) % action_horizon
        if pad_size > 0:
            a = np.concatenate([a, np.tile(a[-1:], (pad_size, 1))], axis=0)
        all_actions.append(a.reshape(-1, action_horizon, a.shape[1]))
    all_actions = np.concatenate(all_actions, axis=0)
    np.random.seed(42)
    np.random.shuffle(all_actions)

    total_mae, total_samples = 0.0, 0
    for i in range(0, len(all_actions), 512):
        batch = torch.tensor(all_actions[i:i+512], dtype=torch.float32, device=device)
        pred = model(batch)['actions_pred']
        total_mae += F.l1_loss(pred, batch, reduction='sum').item()
        total_samples += batch.numel()
    result['shuffled_mae'] = float(total_mae / total_samples)

    return result


# =============================================================================
# Experiment Configurations
# =============================================================================

def get_experiment_configs() -> List[Dict]:
    """
    Returns list of (K, L) configurations.
    K sweep: K ∈ {64, 128, 256, 512}, L=4
    L sweep: L ∈ {1, 2, 4, 8}, K=256
    K=256,L=4 is shared (not duplicated).
    """
    configs = []

    # K sweep (L=4 fixed)
    for K in [64, 128, 256, 512, 1024]:
        configs.append({'num_codes': K, 'num_levels': 4, 'name': f'K{K}_L4'})

    # L sweep (K=256 fixed), skip L=4 (already in K sweep)
    for L in [1, 2, 8, 16]:
        configs.append({'num_codes': 256, 'num_levels': L, 'name': f'K256_L{L}'})

    return configs


# =============================================================================
# Main
# =============================================================================

def setup_distributed():
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')
        device = torch.device(f'cuda:{local_rank}')
        torch.cuda.set_device(device)
        return True, rank, world_size, device
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return False, 0, 1, device


def run_single_experiment(args, cfg, cached_actions, episodes, is_distributed, rank, world_size, device):
    """Run a single K/L configuration."""
    is_main = (rank == 0)
    K, L, name = cfg['num_codes'], cfg['num_levels'], cfg['name']

    if is_main:
        print(f"\n{'='*60}")
        print(f"  Experiment: {name}  (K={K}, L={L})")
        print(f"{'='*60}")

    save_dir = Path(args.output_dir) / name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Check if already completed
    if (save_dir / 'metrics.json').exists() and not args.force:
        if is_main:
            with open(save_dir / 'metrics.json') as f:
                prev = json.load(f)
            print(f"  [SKIP] Already completed. MAE={prev.get('mae', 'N/A')}")
        return

    # Reset seed per experiment (same init for every K/L config, like ablation1)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # Create MSRQ quantizer
    quantizer = MSRQ(
        num_codes=K,
        code_dim=args.code_dim,
        num_levels=L,
        temperature=args.temperature_init,
        learnable_temperature=True,
        learnable_scales=True,
        entropy_reg_weight=1.0,
        temperature_min=args.temperature_min,
        temperature_max=args.temperature_max,
    )

    # Create model
    model = Ablation3Model(
        quantizer=quantizer,
        action_dim=args.action_dim,
        code_dim=args.code_dim,
    ).to(device)

    if is_distributed:
        model = DDP(model, device_ids=[device], find_unused_parameters=True)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_main:
        print(f"  Trainable params: {param_count:,}")

    # Dataset
    dataset = CachedActionsDataset(cached_actions, action_horizon=args.action_horizon)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            drop_last=True, num_workers=0, pin_memory=True)

    # Save config
    if is_main:
        config = {
            'num_codes': K, 'num_levels': L, 'code_dim': args.code_dim,
            'action_dim': args.action_dim, 'action_horizon': args.action_horizon,
            'batch_size': args.batch_size, 'learning_rate': args.learning_rate,
            'max_steps': args.max_steps, 'warmup_steps': args.warmup_steps,
            'seed': args.seed, 'trainable_params': param_count,
            'dataset': args.dataset_name,
        }
        with open(save_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)

    # Train
    start_time = time.time()
    best_mae = train_model(
        model=model, dataloader=dataloader, device=device,
        max_steps=args.max_steps, warmup_steps=args.warmup_steps,
        lr=args.learning_rate, eval_interval=args.eval_freq,
        save_interval=args.save_freq, save_dir=save_dir,
        is_main=is_main, is_distributed=is_distributed,
    )
    train_time = time.time() - start_time

    # Final evaluation (same pipeline as test_ablation1_models.py)
    if is_main:
        model_eval = model.module if is_distributed else model
        model_eval.load_state_dict(torch.load(save_dir / 'best.pt', map_location=device))

        print(f"\n  Running full evaluation (test_ablation1 pipeline)...")
        final_metrics = full_evaluate(model_eval, episodes, args.action_horizon, device)
        final_metrics['best_mae'] = best_mae
        final_metrics['train_time_sec'] = train_time
        final_metrics['num_codes'] = K
        final_metrics['num_levels'] = L
        final_metrics['trainable_params'] = param_count

        with open(save_dir / 'metrics.json', 'w') as f:
            json.dump(final_metrics, f, indent=2)

        print(f"\n  Results for {name}:")
        print(f"    MAE:        {final_metrics['mae']:.6f} ({final_metrics['mae']*1e3:.2f} x1e-3)")
        print(f"    Ent. ratio: {final_metrics.get('entropy_ratio', 0):.1f}%")
        print(f"    Eff. count: {final_metrics.get('effective_count', 0):.1f} / {K}")
        print(f"    Train time: {train_time:.0f}s")


def print_summary(output_dir: str):
    """Print summary table of all experiments."""
    output_dir = Path(output_dir)
    results = []

    for exp_dir in sorted(output_dir.iterdir()):
        metrics_file = exp_dir / 'metrics.json'
        if metrics_file.exists():
            with open(metrics_file) as f:
                m = json.load(f)
            results.append(m)

    if not results:
        print("No results found.")
        return

    print(f"\n{'='*80}")
    print(f"  Ablation 3: K and L Sensitivity (MSRQ on LIBERO-Spatial)")
    print(f"{'='*80}")

    # K sweep
    print(f"\n  K sweep (L=4 fixed):")
    print(f"  {'K':>6}  {'MAE (x1e-3)':>12}  {'Ent. (%)':>9}  {'Eff.':>8}  {'Params':>10}")
    print(f"  {'-'*6}  {'-'*12}  {'-'*9}  {'-'*8}  {'-'*10}")
    for m in sorted(results, key=lambda x: x.get('num_codes', 0)):
        if m.get('num_levels') == 4:
            K = m['num_codes']
            print(f"  {K:>6}  {m['mae']*1e3:>12.2f}  {m.get('entropy_ratio', 0):>8.1f}%  "
                  f"{m.get('effective_count', 0):>7.1f}  {m.get('trainable_params', 0):>10,}")

    # L sweep
    print(f"\n  L sweep (K=256 fixed):")
    print(f"  {'L':>6}  {'MAE (x1e-3)':>12}  {'Ent. (%)':>9}  {'Eff.':>8}  {'Params':>10}")
    print(f"  {'-'*6}  {'-'*12}  {'-'*9}  {'-'*8}  {'-'*10}")
    for m in sorted(results, key=lambda x: x.get('num_levels', 0)):
        if m.get('num_codes') == 256:
            L = m['num_levels']
            print(f"  {L:>6}  {m['mae']*1e3:>12.2f}  {m.get('entropy_ratio', 0):>8.1f}%  "
                  f"{m.get('effective_count', 0):>7.1f}  {m.get('trainable_params', 0):>10,}")

    print()


def main():
    parser = argparse.ArgumentParser(description="Ablation 3: K and L Sensitivity for MSRQ")

    # Experiment selection
    parser.add_argument("--run_all", action="store_true", help="Run all 7 experiments")
    parser.add_argument("--num_codes", type=int, default=256, help="Codebook size K (single run)")
    parser.add_argument("--num_levels", type=int, default=4, help="Number of residual levels L (single run)")
    parser.add_argument("--configs", type=str, nargs='+', default=None,
                        help="Custom K,L pairs e.g. --configs 256,4 128,2 512,8")

    # Data
    parser.add_argument("--data_root_dir", type=str,
                        default="datasets/modified_libero_rlds",
                        help="Root dir for RLDS datasets")
    parser.add_argument("--dataset_name", type=str, default="libero_spatial_no_noops",
                        help="Dataset name")

    # Architecture (fixed)
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--action_horizon", type=int, default=8)
    parser.add_argument("--code_dim", type=int, default=32)

    # Training
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--eval_freq", type=int, default=2500)
    parser.add_argument("--save_freq", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)

    # Temperature (for MSRQ learnable temperature)
    parser.add_argument("--temperature_init", type=float, default=0.1,
                        help="Initial temperature (default: 0.1)")
    parser.add_argument("--temperature_min", type=float, default=None,
                        help="Temperature lower bound (default: None = unclamped)")
    parser.add_argument("--temperature_max", type=float, default=None,
                        help="Temperature upper bound (default: None = unclamped)")

    # Output
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: outputs/ablation3_<timestamp>)")

    # Control
    parser.add_argument("--eval_only", action="store_true", help="Only print summary")
    parser.add_argument("--experiment_dir", type=str, default=None, help="Dir for eval_only")
    parser.add_argument("--force", action="store_true", help="Rerun even if results exist")
    parser.add_argument("--max_samples", type=int, default=None, help="Max data samples to cache")

    args = parser.parse_args()

    # Eval only mode
    if args.eval_only:
        exp_dir = args.experiment_dir or args.output_dir
        if not exp_dir:
            print("Error: --experiment_dir or --output_dir required for --eval_only")
            sys.exit(1)
        print_summary(exp_dir)
        return

    # Setup distributed
    is_distributed, rank, world_size, device = setup_distributed()
    is_main = (rank == 0)

    # Set seed once globally (different per rank for data diversity)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    # Default output dir
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"outputs/ablation3_{timestamp}"

    if is_main:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        print(f"Output: {args.output_dir}")
        print(f"Device: {device}, Distributed: {is_distributed}, World size: {world_size}")

    # Set robot constants BEFORE leap imports for data loading
    import leap.vla.constants as vla_constants
    constants = vla_constants.LIBERO_CONSTANTS
    vla_constants.ROBOT_PLATFORM = "LIBERO"
    vla_constants.NUM_ACTIONS_CHUNK = constants["NUM_ACTIONS_CHUNK"]
    vla_constants.ACTION_DIM = constants["ACTION_DIM"]
    vla_constants.PROPRIO_DIM = constants["PROPRIO_DIM"]
    vla_constants.ACTION_PROPRIO_NORMALIZATION_TYPE = constants["ACTION_PROPRIO_NORMALIZATION_TYPE"]
    if is_main:
        print(f"[Constants] Set to LIBERO: ACTION_DIM={constants['ACTION_DIM']}, "
              f"NUM_ACTIONS_CHUNK={constants['NUM_ACTIONS_CHUNK']}")

    # Cache data (shared across all experiments)
    if is_main:
        print("\nCaching action data (shared across experiments)...")
    cached_actions = cache_actions_from_rlds(
        Path(args.data_root_dir), args.dataset_name,
        max_samples=args.max_samples, world_size=world_size, rank=rank,
    )

    # Load full episodes for evaluation (only on main process)
    episodes = None
    if is_main:
        print("\nLoading episodes for full evaluation...")
        episodes = load_all_episodes(str(args.data_root_dir), args.dataset_name)

    # Determine experiments to run
    if args.run_all:
        configs = get_experiment_configs()
    elif args.configs:
        configs = []
        for pair in args.configs:
            K, L = pair.split(',')
            K, L = int(K), int(L)
            configs.append({'num_codes': K, 'num_levels': L, 'name': f'K{K}_L{L}'})
    else:
        name = f"K{args.num_codes}_L{args.num_levels}"
        configs = [{'num_codes': args.num_codes, 'num_levels': args.num_levels, 'name': name}]

    if is_main:
        print(f"\nExperiments to run: {len(configs)}")
        for cfg in configs:
            print(f"  - {cfg['name']} (K={cfg['num_codes']}, L={cfg['num_levels']})")

    # Run experiments
    for cfg in configs:
        run_single_experiment(args, cfg, cached_actions, episodes, is_distributed, rank, world_size, device)

    # Print summary
    if is_main:
        print_summary(args.output_dir)

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

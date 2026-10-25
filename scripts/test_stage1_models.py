#!/usr/bin/env python3
"""
Test Stage 1 Models - Evaluate quantization methods using consecutive trajectories.

Supports both RLDS and LeRobot data formats.

Usage:
    # RLDS format (original)
    python scripts/test_stage1_models.py \
        --experiment_dir outputs/ablation1_experiment_20260121_210209 \
        --data_dir datasets/modified_libero_rlds \
        --dataset_name libero_spatial_no_noops

    # LeRobot format
    python scripts/test_stage1_models.py \
        --experiment_dir outputs/Stage1-MSRQ \
        --data_dir datasets/lerobot_dataset \
        --data_format lerobot \
        --action_dim 7 \
        --methods msrq

"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import tqdm

# For dimensionality reduction
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: UMAP not installed. Install with: pip install umap-learn")

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from leap.models.quantizers import (
    BaseQuantizer,
    VQVAEGradient,
    VQVAEEMA,
    SimVQ,
    SimRVQ,
    OptVQ,
    OptRVQ,
    RVQEMA,
    RVQCommitment,
    SoftVQ,
    SoftRVQ,
    MSRQ,
)


# =============================================================================
# Model Architecture (copied from ablation1_quantization.py)
# =============================================================================

import torch.nn as nn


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
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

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
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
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
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(code_dim, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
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


class Ablation1Model(nn.Module):
    """Complete model for Ablation 1: Encoder + Quantizer + Decoder."""

    def __init__(
        self,
        quantizer: BaseQuantizer,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        use_full_stage1_loss: bool = False,
        motion_loss_weight: float = 0.1,
        code_balancing_loss_weight: float = 0.3,
    ):
        super().__init__()

        self.use_full_stage1_loss = use_full_stage1_loss
        self.motion_loss_weight = motion_loss_weight
        self.code_balancing_loss_weight = code_balancing_loss_weight

        self.encoder = ActionEncoder(
            action_dim=action_dim,
            code_dim=code_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
        )

        self.quantizer = quantizer

        self.decoder = ActionDecoder(
            action_dim=action_dim,
            code_dim=code_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
        )

    def forward(self, actions: torch.Tensor, return_metrics: bool = False) -> Dict[str, torch.Tensor]:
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


# =============================================================================
# Quantizer Factory
# =============================================================================

def create_quantizer(method: str, config: dict) -> BaseQuantizer:
    """Create a quantizer by method name."""
    num_codes = config.get('num_codes', 256)
    code_dim = config.get('code_dim', 32)
    num_levels = config.get('num_levels', 4)
    commitment_weight = config.get('commitment_weight', 0.25)
    temperature = config.get('temperature', 0.1)
    temperature_min = config.get('temperature_min', None)
    temperature_max = config.get('temperature_max', None)

    method = method.lower().replace('-', '_').replace(' ', '_')

    # Discrete - Single Level
    if method == 'vqvae_gradient' or method == 'vq_vae_gradient':
        return VQVAEGradient(num_codes=num_codes, code_dim=code_dim, commitment_weight=commitment_weight)
    elif method == 'vqvae_ema' or method == 'vq_vae_ema':
        return VQVAEEMA(num_codes=num_codes, code_dim=code_dim, commitment_weight=commitment_weight)
    elif method == 'simvq':
        return SimVQ(num_codes=num_codes, code_dim=code_dim, beta=commitment_weight)
    elif method == 'optvq':
        return OptVQ(num_codes=num_codes, code_dim=code_dim, beta=commitment_weight)
    # Discrete - Multi Level (RVQ)
    elif method == 'simrvq' or method == 'simrvq_4l':
        return SimRVQ(num_codes=num_codes, code_dim=code_dim, num_levels=num_levels, beta=commitment_weight)
    elif method == 'optrvq':
        return OptRVQ(num_codes=num_codes, code_dim=code_dim, num_levels=num_levels, beta=commitment_weight)
    elif method == 'rvq_ema' or method == 'rvq_vae_ema':
        return RVQEMA(num_codes=num_codes, code_dim=code_dim, num_levels=num_levels, commitment_weight=commitment_weight)
    elif method == 'rvq_commitment' or method == 'rvq_vae_commit':
        return RVQCommitment(num_codes=num_codes, code_dim=code_dim, num_levels=num_levels, commitment_weight=commitment_weight)
    # Continuous
    elif method == 'softvq':
        return SoftVQ(num_codes=num_codes, code_dim=code_dim, commitment_weight=commitment_weight, temperature=0.07)
    elif method == 'softrvq':
        return SoftRVQ(num_codes=num_codes, code_dim=code_dim, num_levels=num_levels, temperature=0.07)
    elif method == 'msrq_single':
        return MSRQ(num_codes=num_codes, code_dim=code_dim, num_levels=1, temperature=temperature, learnable_temperature=True, learnable_scales=True, entropy_reg_weight=1.0, temperature_min=temperature_min, temperature_max=temperature_max)
    elif method == 'msrq':
        return MSRQ(num_codes=num_codes, code_dim=code_dim, num_levels=num_levels, temperature=temperature, learnable_temperature=True, temperature_min=temperature_min, temperature_max=temperature_max)
    elif method == 'msrq_full':
        return MSRQ(num_codes=num_codes, code_dim=code_dim, num_levels=num_levels, temperature=temperature, learnable_temperature=True, learnable_scales=True, entropy_reg_weight=1.0, temperature_min=temperature_min, temperature_max=temperature_max)
    else:
        raise ValueError(f"Unknown quantizer method: {method}")


# =============================================================================
# Data Loading (consecutive trajectories like test_stage1_checkpoint.py)
# =============================================================================

def apply_libero_gripper_transform(actions):
    """Apply LIBERO gripper transform to match training data."""
    actions = actions.copy()
    gripper = actions[..., -1]
    gripper = 1 - np.clip(gripper, 0, 1)
    actions[..., -1] = gripper
    return actions


def apply_calvin_gripper_transform(actions):
    """Apply CALVIN gripper transform to match training data.

    CALVIN: +1 = open, -1 = close. Clip to [0, 1] so 1=open, 0=close.
    No invert needed (unlike LIBERO where gripper polarity is opposite).
    """
    actions = actions.copy()
    gripper = actions[..., -1]
    gripper = np.clip(gripper, 0, 1)
    actions[..., -1] = gripper
    return actions


def _apply_gripper_transform(actions, robot_platform):
    """Apply the appropriate gripper transform based on robot platform."""
    if robot_platform == "LIBERO":
        return apply_libero_gripper_transform(actions)
    elif robot_platform == "CALVIN":
        return apply_calvin_gripper_transform(actions)
    return actions


def _detect_robot_platform(dataset_name, robot_platform=None):
    """Auto-detect robot platform from dataset name if not specified."""
    if robot_platform is not None:
        return robot_platform
    name = dataset_name.lower()
    if 'libero' in name:
        return "LIBERO"
    elif 'calvin' in name:
        return "CALVIN"
    elif 'bridge' in name:
        return "BRIDGE"
    elif 'aloha' in name:
        return "ALOHA"
    return "LIBERO"  # default


def load_all_episodes(data_dir: str, dataset_name: str, max_episodes: int = None, robot_platform: str = None, split: str = "train"):
    """Load all episodes from RLDS dataset as continuous trajectories."""
    import tensorflow_datasets as tfds

    print(f"\nLoading all episodes from {dataset_name} (split={split})...")

    ds = tfds.load(dataset_name, data_dir=data_dir, split=split)

    platform = _detect_robot_platform(dataset_name, robot_platform)

    episodes = []
    for i, episode in enumerate(ds):
        if max_episodes is not None and i >= max_episodes:
            break

        episode_actions = []
        instruction = None

        for step in episode["steps"]:
            action = step["action"].numpy()
            episode_actions.append(action)

            if instruction is None:
                lang = step["language_instruction"]
                if hasattr(lang, 'numpy'):
                    instruction = lang.numpy().decode('utf-8')
                else:
                    instruction = str(lang)

        episode_actions = np.array(episode_actions)

        episode_actions = _apply_gripper_transform(episode_actions, platform)

        episodes.append({
            "actions": episode_actions,
            "instruction": instruction,
            "num_steps": len(episode_actions),
            "episode_id": i,
        })

    print(f"Loaded {len(episodes)} episodes (platform={platform})")
    return episodes


def load_episodes_per_task(data_dir: str, dataset_name: str, num_tasks: int = 10, episodes_per_task: int = 1, robot_platform: str = None, split: str = "train"):
    """Load one episode from each unique task in the dataset."""
    import tensorflow_datasets as tfds

    print(f"\nLoading {num_tasks} different tasks from {dataset_name} (split={split})...")

    ds = tfds.load(dataset_name, data_dir=data_dir, split=split)

    platform = _detect_robot_platform(dataset_name, robot_platform)

    task_episodes = {}

    print("  Scanning dataset for unique tasks...")
    for episode in ds:
        instruction = None
        for step in episode["steps"]:
            lang = step["language_instruction"]
            if hasattr(lang, 'numpy'):
                instruction = lang.numpy().decode('utf-8')
            else:
                instruction = str(lang)
            break

        if instruction is None:
            continue

        if instruction not in task_episodes:
            task_episodes[instruction] = []

        if len(task_episodes[instruction]) < episodes_per_task:
            episode_actions = []
            for step in episode["steps"]:
                action = step["action"].numpy()
                episode_actions.append(action)

            episode_actions = np.array(episode_actions)

            episode_actions = _apply_gripper_transform(episode_actions, platform)

            task_episodes[instruction].append({
                "actions": episode_actions,
                "instruction": instruction,
                "num_steps": len(episode_actions)
            })

        if len(task_episodes) >= num_tasks:
            all_have_enough = all(len(eps) >= episodes_per_task for eps in task_episodes.values())
            if all_have_enough:
                break

    episodes = []
    for task_id, (instruction, eps_list) in enumerate(task_episodes.items()):
        if task_id >= num_tasks:
            break
        for ep in eps_list[:episodes_per_task]:
            ep["task_id"] = task_id
            episodes.append(ep)

    print(f"  Found {len(task_episodes)} unique tasks")
    print(f"  Loaded {len(episodes)} episodes from {min(len(task_episodes), num_tasks)} tasks")

    return episodes


# =============================================================================
# LeRobot Data Loading
# =============================================================================

def load_all_episodes_from_lerobot(data_dir: str, max_episodes: int = None):
    """Load all episodes from LeRobot format dataset (parquet files).

    Returns:
        episodes: list of dicts with "actions" (normalized to [-1,1]) and "actions_raw" (original).
        Each dict also includes "action_q01" and "action_q99" for later un-normalization.
    """
    import pyarrow.parquet as pq
    import pyarrow as pa

    data_path = Path(data_dir)
    parquet_files = sorted(data_path.glob("data/chunk-*/*.parquet"))
    assert len(parquet_files) > 0, f"No parquet files found in {data_path}/data/"

    print(f"\nLoading episodes from LeRobot dataset: {data_dir}")

    table = pa.concat_tables([pq.read_table(str(f)) for f in parquet_files])
    df = table.to_pandas()

    # Compute BOUNDS_Q99 normalization stats (must match training pipeline)
    all_actions = np.stack(df['action'].values)
    action_q01 = np.percentile(all_actions, 1, axis=0)
    action_q99 = np.percentile(all_actions, 99, axis=0)
    range_ = action_q99 - action_q01 + 1e-8
    constant_mask = (action_q99 - action_q01) < 1e-8
    print(f"  Action q01: {action_q01}")
    print(f"  Action q99: {action_q99}")

    episodes = []
    ep_indices = sorted(df['episode_index'].unique())
    if max_episodes is not None:
        ep_indices = ep_indices[:max_episodes]

    for ep_idx in ep_indices:
        ep_df = df[df['episode_index'] == ep_idx].sort_values('frame_index')
        actions_raw = np.stack(ep_df['action'].values).astype(np.float32)

        # Apply BOUNDS_Q99: matches stage1_msrq/data/dataset.py training pipeline
        actions_norm = 2.0 * (actions_raw - action_q01) / range_ - 1.0
        actions_norm[..., constant_mask] = 0.0
        actions_norm = np.clip(actions_norm, -1.0, 1.0).astype(np.float32)

        task_idx = ep_df['task_index'].iloc[0] if 'task_index' in ep_df.columns else 0

        episodes.append({
            "actions": actions_norm,           # what the model sees / what MAE is computed on
            "actions_raw": actions_raw,        # original units
            "action_q01": action_q01,
            "action_q99": action_q99,
            "instruction": f"task_{task_idx}",
            "num_steps": len(actions_norm),
            "episode_id": int(ep_idx),
            "task_id": int(task_idx),
        })

    print(f"Loaded {len(episodes)} episodes (action_dim={episodes[0]['actions'].shape[1]}, BOUNDS_Q99 normalized)")
    return episodes


def load_episodes_per_task_from_lerobot(data_dir: str, num_tasks: int = 10, episodes_per_task: int = 1):
    """Load one episode per task from LeRobot dataset."""
    all_episodes = load_all_episodes_from_lerobot(data_dir)

    task_episodes = {}
    for ep in all_episodes:
        task_key = ep['instruction']
        if task_key not in task_episodes:
            task_episodes[task_key] = []
        if len(task_episodes[task_key]) < episodes_per_task:
            task_episodes[task_key].append(ep)

    episodes = []
    for task_id, (task_key, eps_list) in enumerate(task_episodes.items()):
        if task_id >= num_tasks:
            break
        for ep in eps_list[:episodes_per_task]:
            ep['task_id'] = task_id
            episodes.append(ep)

    print(f"  Selected {len(episodes)} episodes from {min(len(task_episodes), num_tasks)} tasks")
    return episodes


# =============================================================================
# Evaluation Functions
# =============================================================================

@torch.no_grad()
def test_continuous_episode(model: Ablation1Model, episode_actions: np.ndarray, action_horizon: int, device: torch.device):
    """Test VQ-VAE reconstruction on a continuous episode."""
    model.eval()

    num_steps = len(episode_actions)
    action_dim = episode_actions.shape[1]

    # Pad to multiple of action_horizon
    pad_size = (action_horizon - num_steps % action_horizon) % action_horizon
    if pad_size > 0:
        episode_actions_padded = np.concatenate([
            episode_actions,
            np.tile(episode_actions[-1:], (pad_size, 1))
        ], axis=0)
    else:
        episode_actions_padded = episode_actions

    # Reshape into chunks
    num_chunks = len(episode_actions_padded) // action_horizon
    actions_chunked = episode_actions_padded.reshape(num_chunks, action_horizon, action_dim)

    actions_tensor = torch.tensor(actions_chunked, dtype=torch.float32, device=device)

    # Encode -> Quantize -> Decode
    # Note: Use the same interface as test_stage1_checkpoint.py
    z_e = model.encoder(actions_tensor)

    # Call quantizer with training=False explicitly if supported
    if hasattr(model.quantizer, 'forward'):
        import inspect
        sig = inspect.signature(model.quantizer.forward)
        if 'training' in sig.parameters:
            q_output = model.quantizer(z_e, training=False)
        else:
            q_output = model.quantizer(z_e)
    else:
        q_output = model.quantizer(z_e)

    reconstructed = model.decoder(q_output.z_q)

    # Flatten back to continuous
    reconstructed_flat = reconstructed.cpu().numpy().reshape(-1, action_dim)

    # Remove padding
    reconstructed_flat = reconstructed_flat[:num_steps]

    return reconstructed_flat


@torch.no_grad()
def evaluate_all_episodes(model: Ablation1Model, episodes: List[dict], action_horizon: int, device: torch.device):
    """Evaluate model on all episodes and compute aggregate metrics."""
    model.eval()

    all_mae = []
    all_mse = []
    regional_stats = {'begin': [], 'middle': [], 'end': []}
    per_dim_errors = []

    for ep in tqdm.tqdm(episodes, desc="Evaluating episodes"):
        gt_actions = ep['actions']
        pred_actions = test_continuous_episode(model, gt_actions, action_horizon, device)

        # Compute errors
        errors = np.abs(gt_actions - pred_actions)
        mae = np.mean(errors)
        mse = np.mean((gt_actions - pred_actions) ** 2)

        all_mae.append(mae)
        all_mse.append(mse)
        per_dim_errors.append(np.mean(errors, axis=0))

        # Regional analysis
        num_steps = len(gt_actions)
        region_size = max(1, num_steps // 3)
        regional_stats['begin'].append(np.mean(errors[:region_size]))
        regional_stats['middle'].append(np.mean(errors[region_size:2*region_size]))
        regional_stats['end'].append(np.mean(errors[2*region_size:]))

    # Aggregate metrics
    results = {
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

    return results


@torch.no_grad()
def evaluate_shuffled_batches(model: Ablation1Model, episodes: List[dict], action_horizon: int, device: torch.device, num_batches: int = 100):
    """
    Evaluate using shuffled batches (same as training evaluation).
    This should produce results comparable to ablation1's evaluate() function.
    """
    model.eval()

    # Collect all actions and reshape to (N, action_horizon, action_dim)
    all_actions = []
    for ep in episodes:
        actions = ep['actions']
        num_steps = len(actions)
        action_dim = actions.shape[1]

        # Pad to multiple of action_horizon
        pad_size = (action_horizon - num_steps % action_horizon) % action_horizon
        if pad_size > 0:
            actions = np.concatenate([actions, np.tile(actions[-1:], (pad_size, 1))], axis=0)

        # Reshape into chunks
        num_chunks = len(actions) // action_horizon
        chunks = actions.reshape(num_chunks, action_horizon, action_dim)
        all_actions.append(chunks)

    all_actions = np.concatenate(all_actions, axis=0)  # (N, T, D)

    # Shuffle
    np.random.seed(42)
    np.random.shuffle(all_actions)

    # Evaluate in batches
    batch_size = 512
    total_mae = 0.0
    total_samples = 0

    for i in range(0, len(all_actions), batch_size):
        batch_actions = all_actions[i:i+batch_size]
        actions_tensor = torch.tensor(batch_actions, dtype=torch.float32, device=device)

        output = model(actions_tensor)
        pred = output['actions_pred']

        mae = F.l1_loss(pred, actions_tensor, reduction='sum').item()
        total_mae += mae
        total_samples += batch_actions.size if isinstance(batch_actions, np.ndarray) else batch_actions.numel()

    avg_mae = total_mae / total_samples

    return {'shuffled_mae': float(avg_mae)}


@torch.no_grad()
def compute_utilization_metrics(model: Ablation1Model, episodes: List[dict], action_horizon: int, device: torch.device):
    """
    Compute codebook utilization metrics across all episodes.

    IMPORTANT: We accumulate attention weights across ALL data first,
    then compute metrics once. This is the correct way to compute
    entropy-based metrics (not averaging per-batch metrics).
    """
    model.eval()

    num_levels = model.quantizer.num_levels
    num_codes = model.quantizer.num_codes

    # Accumulators for attention weights per level
    level_attention_sums = [np.zeros(num_codes) for _ in range(num_levels)]
    level_top1_counts = [np.zeros(num_codes) for _ in range(num_levels)]
    total_samples = 0

    # Process all episodes
    for ep in tqdm.tqdm(episodes, desc="Computing utilization", leave=False):
        gt_actions = ep['actions']
        num_steps = len(gt_actions)
        action_dim = gt_actions.shape[1]

        # Pad and reshape
        pad_size = (action_horizon - num_steps % action_horizon) % action_horizon
        if pad_size > 0:
            actions_padded = np.concatenate([gt_actions, np.tile(gt_actions[-1:], (pad_size, 1))], axis=0)
        else:
            actions_padded = gt_actions

        num_chunks = len(actions_padded) // action_horizon
        actions_chunked = actions_padded.reshape(num_chunks, action_horizon, action_dim)
        actions_tensor = torch.tensor(actions_chunked, dtype=torch.float32, device=device)

        # Get quantizer output
        z_e = model.encoder(actions_tensor)
        q_output = model.quantizer(z_e)

        # Get attention weights
        if q_output.attention_weights is not None:
            attn = q_output.attention_weights  # (B, T, L, K) or (B, T, K)
            if attn.dim() == 3:
                attn = attn.unsqueeze(2)  # (B, T, 1, K)

            B, T, L, K = attn.shape
            total_samples += B * T

            for level in range(L):
                level_attn = attn[:, :, level, :].reshape(-1, K)  # (B*T, K)

                # Accumulate attention weights
                level_attention_sums[level] += level_attn.sum(dim=0).cpu().numpy()

                # Accumulate top-1 counts
                top1_indices = level_attn.argmax(dim=-1).cpu().numpy()
                for idx in top1_indices:
                    level_top1_counts[level][idx] += 1

        # For discrete methods, use indices
        elif q_output.indices is not None:
            indices = q_output.indices  # (B, T, L) or (B, T)
            if indices.dim() == 2:
                indices = indices.unsqueeze(-1)

            B, T, L = indices.shape
            total_samples += B * T

            for level in range(L):
                level_indices = indices[:, :, level].reshape(-1).cpu().numpy()
                for idx in level_indices:
                    level_top1_counts[level][int(idx)] += 1

    # Compute metrics from accumulated data
    result = {}

    all_effective_util = []
    all_top1_argmax = []
    all_entropy_ratio = []
    all_effective_count = []

    for level in range(num_levels):
        # Determine which distribution to use for entropy
        # Soft methods: use attention sums
        # Discrete methods: use top-1 counts
        if np.sum(level_attention_sums[level]) > 0:
            # Soft method: use attention distribution
            dist = level_attention_sums[level]
        elif np.sum(level_top1_counts[level]) > 0:
            # Discrete method: use selection frequency
            dist = level_top1_counts[level]
        else:
            continue

        # Normalize to probability distribution
        probs = dist / dist.sum()

        # Effective utilization: codes with prob > 10% of uniform
        threshold = 1.0 / num_codes
        effective_codes = np.sum(probs > threshold * 0.1)
        effective_util = effective_codes / num_codes * 100
        all_effective_util.append(effective_util)

        # Entropy from distribution
        probs_nonzero = probs[probs > 0]
        entropy = -np.sum(probs_nonzero * np.log(probs_nonzero))
        max_entropy = np.log(num_codes)
        entropy_ratio = entropy / max_entropy * 100
        effective_count = np.exp(entropy)

        all_entropy_ratio.append(entropy_ratio)
        all_effective_count.append(effective_count)

        result[f'level{level}_entropy_ratio'] = entropy_ratio
        result[f'level{level}_effective_count'] = effective_count
        result[f'level{level}_effective_util'] = effective_util

        # Top-1 utilization (unique codes used)
        if np.sum(level_top1_counts[level]) > 0:
            top1_total = level_top1_counts[level]
            unique_codes = np.sum(top1_total > 0)
            top1_argmax = unique_codes / num_codes * 100
            all_top1_argmax.append(top1_argmax)
            result[f'level{level}_top1_argmax'] = top1_argmax

    # Average across levels
    if all_effective_util:
        result['top1_utilization'] = np.mean(all_effective_util)
    if all_top1_argmax:
        result['top1_argmax_utilization'] = np.mean(all_top1_argmax)
    if all_entropy_ratio:
        result['entropy_ratio'] = np.mean(all_entropy_ratio)
    if all_effective_count:
        result['effective_count'] = np.mean(all_effective_count)

    result['total_samples'] = total_samples

    return result


# =============================================================================
# Visualization Analysis Functions
# =============================================================================

@torch.no_grad()
def extract_quantization_features(
    model: Ablation1Model,
    episodes: List[dict],
    action_horizon: int,
    device: torch.device,
    max_samples: int = 5000
):
    """
    Extract z_e, z_q, indices, and prototypes from consecutive trajectories.

    Returns dict with:
        - z_e_all_levels: List[np.ndarray] - (N, T, D) per level
        - z_q_all_levels: List[np.ndarray] - (N, T, D) per level
        - indices_all_levels: List[np.ndarray] - (N, T) per level (if available)
        - prototypes: List[np.ndarray] - (K, D) per level
        - soft_assignments: List[np.ndarray] - (N, T, K) per level (if available)
        - actions: np.ndarray - (N, T, action_dim)
    """
    model.eval()

    num_levels = model.quantizer.num_levels
    num_codes = model.quantizer.num_codes
    code_dim = model.quantizer.code_dim

    # Collect consecutive trajectory chunks
    all_actions = []
    for ep in episodes:
        actions = ep['actions']
        num_steps = len(actions)
        action_dim = actions.shape[1]

        # Pad to action_horizon multiples
        pad_size = (action_horizon - num_steps % action_horizon) % action_horizon
        if pad_size > 0:
            actions = np.concatenate([actions, np.tile(actions[-1:], (pad_size, 1))], axis=0)

        # Reshape into chunks
        num_chunks = len(actions) // action_horizon
        chunks = actions.reshape(num_chunks, action_horizon, action_dim)
        all_actions.append(chunks)

    all_actions = np.concatenate(all_actions, axis=0)  # (N, T, D)

    # Limit samples if too many
    if len(all_actions) > max_samples:
        indices = np.random.choice(len(all_actions), max_samples, replace=False)
        all_actions = all_actions[indices]

    # Extract features in batches
    batch_size = 512
    z_e_all = []
    z_q_all = []
    indices_all = []
    soft_attn_all = []

    for i in tqdm.tqdm(range(0, len(all_actions), batch_size), desc="Extracting features"):
        batch = all_actions[i:i+batch_size]
        batch_tensor = torch.tensor(batch, dtype=torch.float32, device=device)

        # Forward pass
        z_e = model.encoder(batch_tensor)  # (B, T, D)
        q_output = model.quantizer(z_e)

        z_e_all.append(z_e.cpu().numpy())
        z_q_all.append(q_output.z_q.cpu().numpy())

        if q_output.indices is not None:
            indices_all.append(q_output.indices.cpu().numpy())

        if q_output.attention_weights is not None:
            soft_attn_all.append(q_output.attention_weights.cpu().numpy())

    # Concatenate batches
    z_e_concat = np.concatenate(z_e_all, axis=0)  # (N, T, D)
    z_q_concat = np.concatenate(z_q_all, axis=0)

    # For multi-level quantizers, we need to extract per-level features
    # Check if quantizer has get_level_outputs method
    if hasattr(model.quantizer, 'get_level_outputs'):
        # Re-run with level outputs
        z_e_levels = [[] for _ in range(num_levels)]
        z_q_levels = [[] for _ in range(num_levels)]
        indices_levels = [[] for _ in range(num_levels)]

        for i in range(0, len(all_actions), batch_size):
            batch = all_actions[i:i+batch_size]
            batch_tensor = torch.tensor(batch, dtype=torch.float32, device=device)
            z_e = model.encoder(batch_tensor)

            # Get per-level outputs
            level_outputs = model.quantizer.get_level_outputs(z_e)
            for level in range(num_levels):
                z_e_levels[level].append(level_outputs[level]['z_e'].cpu().numpy())
                z_q_levels[level].append(level_outputs[level]['z_q'].cpu().numpy())
                if 'indices' in level_outputs[level]:
                    indices_levels[level].append(level_outputs[level]['indices'].cpu().numpy())

        z_e_all_levels = [np.concatenate(z_e_levels[l], axis=0) for l in range(num_levels)]
        z_q_all_levels = [np.concatenate(z_q_levels[l], axis=0) for l in range(num_levels)]
        indices_all_levels = [np.concatenate(indices_levels[l], axis=0) if indices_levels[l] else None for l in range(num_levels)]
    else:
        # Single level or need to parse from indices
        if indices_all:
            indices_concat = np.concatenate(indices_all, axis=0)
            if indices_concat.ndim == 3:  # (N, T, L)
                indices_all_levels = [indices_concat[:, :, l] for l in range(num_levels)]
            else:  # (N, T) - single level
                indices_all_levels = [indices_concat]
        else:
            indices_all_levels = [None] * num_levels

        # For z_e/z_q, use aggregated version for all levels
        z_e_all_levels = [z_e_concat for _ in range(num_levels)]
        z_q_all_levels = [z_q_concat for _ in range(num_levels)]

    # Extract prototypes
    prototypes = []
    for level in range(num_levels):
        if hasattr(model.quantizer, 'get_codebook'):
            proto = model.quantizer.get_codebook(level).detach().cpu().numpy()
        elif hasattr(model.quantizer, 'prototypes'):
            proto = model.quantizer.prototypes[level].detach().cpu().numpy()
        elif hasattr(model.quantizer, 'codebook'):
            proto = model.quantizer.codebook.detach().cpu().numpy()
        else:
            proto = None
        prototypes.append(proto)

    # Soft assignments
    if soft_attn_all:
        soft_attn_concat = np.concatenate(soft_attn_all, axis=0)
        if soft_attn_concat.ndim == 4:  # (N, T, L, K)
            soft_assignments = [soft_attn_concat[:, :, l, :] for l in range(num_levels)]
        else:  # (N, T, K)
            soft_assignments = [soft_attn_concat]
    else:
        soft_assignments = [None] * num_levels

    return {
        'z_e_all_levels': z_e_all_levels,
        'z_q_all_levels': z_q_all_levels,
        'indices_all_levels': indices_all_levels,
        'prototypes': prototypes,
        'soft_assignments': soft_assignments,
        'actions': all_actions,
        'num_levels': num_levels,
        'num_codes': num_codes,
        'code_dim': code_dim,
    }


def visualize_dimensionality_reduction(features_dict, output_dir: Path, method_name: str, use_umap: bool = True):
    """
    Visualize z_e, z_q, and prototypes in 2D using UMAP/t-SNE/PCA.
    Creates one figure with subplots for each level.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    z_e_levels = features_dict['z_e_all_levels']
    z_q_levels = features_dict['z_q_all_levels']
    prototypes = features_dict['prototypes']
    num_levels = features_dict['num_levels']

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()

    for level in range(min(num_levels, 4)):
        ax = axes[level]

        z_e = z_e_levels[level]  # (N, T, D)
        z_q = z_q_levels[level]
        proto = prototypes[level]

        if z_e is None or proto is None:
            continue

        # Flatten temporal dimension
        N, T, D = z_e.shape
        z_e_flat = z_e.reshape(-1, D)  # (N*T, D)
        z_q_flat = z_q.reshape(-1, D)

        # Sample if too many points
        max_points = 2000
        if len(z_e_flat) > max_points:
            indices = np.random.choice(len(z_e_flat), max_points, replace=False)
            z_e_flat = z_e_flat[indices]
            z_q_flat = z_q_flat[indices]

        # Combine for joint dimensionality reduction
        combined = np.vstack([z_e_flat, z_q_flat, proto])

        # Apply dimensionality reduction
        if use_umap and HAS_UMAP:
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
            reduced = reducer.fit_transform(combined)
            method_str = "UMAP"
        else:
            reducer = PCA(n_components=2, random_state=42)
            reduced = reducer.fit_transform(combined)
            method_str = "PCA"

        # Split back
        n_ze = len(z_e_flat)
        n_zq = len(z_q_flat)
        n_proto = len(proto)

        z_e_2d = reduced[:n_ze]
        z_q_2d = reduced[n_ze:n_ze+n_zq]
        proto_2d = reduced[n_ze+n_zq:]

        # Plot
        ax.scatter(z_e_2d[:, 0], z_e_2d[:, 1], c='blue', alpha=0.3, s=10, label='z_e (encoder output)')
        ax.scatter(z_q_2d[:, 0], z_q_2d[:, 1], c='red', alpha=0.3, s=10, label='z_q (quantized)')
        ax.scatter(proto_2d[:, 0], proto_2d[:, 1], c='black', marker='x', s=50, alpha=0.8, label='Prototypes')

        ax.set_title(f'{method_name} - Level {level} ({method_str})')
        ax.set_xlabel(f'{method_str} Dim 1')
        ax.set_ylabel(f'{method_str} Dim 2')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / f'{method_name}_dimreduction.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved dimensionality reduction plot: {output_dir / f'{method_name}_dimreduction.png'}")


def visualize_prototype_matching_heatmap(features_dict, output_dir: Path, method_name: str, num_chunks: int = 5):
    """
    Visualize prototype matching as heatmaps for selected trajectory chunks.
    Shows (T=action_horizon) x (K=num_codes) heatmap of distances/probabilities.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    z_e_levels = features_dict['z_e_all_levels']
    prototypes = features_dict['prototypes']
    soft_assignments = features_dict['soft_assignments']
    num_levels = features_dict['num_levels']
    num_codes = features_dict['num_codes']

    # Select random chunks
    num_available = z_e_levels[0].shape[0]
    chunk_indices = np.random.choice(num_available, min(num_chunks, num_available), replace=False)

    for chunk_idx in chunk_indices:
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        axes = axes.flatten()

        for level in range(min(num_levels, 4)):
            ax = axes[level]

            z_e = z_e_levels[level][chunk_idx]  # (T, D)
            proto = prototypes[level]  # (K, D)

            if z_e is None or proto is None:
                continue

            T, D = z_e.shape
            K = proto.shape[0]

            # Compute distances: (T, K)
            z_e_torch = torch.from_numpy(z_e).float()
            proto_torch = torch.from_numpy(proto).float()
            distances = torch.cdist(z_e_torch, proto_torch, p=2.0).numpy()  # (T, K)

            # If soft assignments available, use that instead
            if soft_assignments[level] is not None:
                soft_attn = soft_assignments[level][chunk_idx]  # (T, K)
                data_to_plot = soft_attn
                title_suffix = "Soft Assignment Probs"
                cmap = 'YlOrRd'
                vmin, vmax = 0, soft_attn.max()
            else:
                # Use negative distances (higher = closer)
                data_to_plot = -distances
                title_suffix = "Negative L2 Distance (higher=closer)"
                cmap = 'RdYlBu_r'
                vmin, vmax = data_to_plot.min(), data_to_plot.max()

            # Plot heatmap
            im = ax.imshow(data_to_plot.T, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
            ax.set_xlabel('Timestep')
            ax.set_ylabel('Prototype Index')
            ax.set_title(f'{method_name} - Level {level}\nChunk #{chunk_idx} - {title_suffix}')

            # Mark selected codes if discrete
            if features_dict['indices_all_levels'][level] is not None:
                indices = features_dict['indices_all_levels'][level][chunk_idx]  # (T,)
                for t, idx in enumerate(indices):
                    ax.plot(t, idx, 'go', markersize=8, markeredgecolor='white', markeredgewidth=1.5)

            plt.colorbar(im, ax=ax)

        plt.tight_layout()
        plt.savefig(output_dir / f'{method_name}_matching_chunk{chunk_idx}.png', dpi=150, bbox_inches='tight')
        plt.close()

    print(f"  Saved {len(chunk_indices)} matching heatmap plots")


def visualize_code_utilization(features_dict, output_dir: Path, method_name: str):
    """
    Visualize codebook utilization as bar plots for each level.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    indices_levels = features_dict['indices_all_levels']
    soft_assignments = features_dict['soft_assignments']
    num_levels = features_dict['num_levels']
    num_codes = features_dict['num_codes']

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for level in range(min(num_levels, 4)):
        ax = axes[level]

        # Compute usage frequency
        usage = np.zeros(num_codes)

        if soft_assignments[level] is not None:
            # Soft: sum attention weights
            soft_attn = soft_assignments[level]  # (N, T, K)
            usage = soft_attn.sum(axis=(0, 1))
        elif indices_levels[level] is not None:
            # Discrete: count occurrences
            indices = indices_levels[level].flatten()
            for idx in indices:
                usage[int(idx)] += 1
        else:
            continue

        # Normalize
        usage = usage / usage.sum() * 100  # Percentage

        # Plot
        ax.bar(range(num_codes), usage, color='steelblue', alpha=0.7)
        ax.set_xlabel('Prototype Index')
        ax.set_ylabel('Usage (%)')
        ax.set_title(f'{method_name} - Level {level} Codebook Utilization')
        ax.grid(True, alpha=0.3, axis='y')

        # Add statistics
        threshold = 100.0 / num_codes * 0.1  # 10% of uniform
        used_codes = np.sum(usage > threshold)
        ax.text(0.98, 0.98, f'Used codes: {used_codes}/{num_codes} ({used_codes/num_codes*100:.1f}%)',
                transform=ax.transAxes, ha='right', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_dir / f'{method_name}_utilization.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved utilization plot: {output_dir / f'{method_name}_utilization.png'}")


def visualize_quantization_error_distribution(features_dict, output_dir: Path, method_name: str):
    """
    Visualize quantization error ||z_e - z_q|| distribution for each level.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    z_e_levels = features_dict['z_e_all_levels']
    z_q_levels = features_dict['z_q_all_levels']
    num_levels = features_dict['num_levels']

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for level in range(min(num_levels, 4)):
        ax = axes[level]

        z_e = z_e_levels[level]
        z_q = z_q_levels[level]

        if z_e is None or z_q is None:
            continue

        # Compute L2 error per timestep
        errors = np.linalg.norm(z_e - z_q, axis=-1)  # (N, T)
        errors_flat = errors.flatten()

        # Plot histogram
        ax.hist(errors_flat, bins=50, color='coral', alpha=0.7, edgecolor='black')
        ax.set_xlabel('||z_e - z_q|| (L2 Distance)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{method_name} - Level {level} Quantization Error')
        ax.grid(True, alpha=0.3, axis='y')

        # Add statistics
        mean_error = errors_flat.mean()
        std_error = errors_flat.std()
        ax.axvline(mean_error, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_error:.4f}')
        ax.axvline(mean_error + std_error, color='orange', linestyle=':', linewidth=2, label=f'±1σ: {std_error:.4f}')
        ax.axvline(mean_error - std_error, color='orange', linestyle=':', linewidth=2)
        ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / f'{method_name}_error_dist.png', dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved error distribution plot: {output_dir / f'{method_name}_error_dist.png'}")


def run_visualization_analysis(model: Ablation1Model, episodes: List[dict], action_horizon: int,
                                device: torch.device, output_dir: Path, method_name: str):
    """
    Run complete visualization analysis for a quantization method.
    """
    print(f"  Running visualization analysis...")

    # Extract features
    features_dict = extract_quantization_features(model, episodes, action_horizon, device, max_samples=5000)

    # Generate visualizations
    visualize_dimensionality_reduction(features_dict, output_dir, method_name, use_umap=HAS_UMAP)
    visualize_prototype_matching_heatmap(features_dict, output_dir, method_name, num_chunks=5)
    visualize_code_utilization(features_dict, output_dir, method_name)
    visualize_quantization_error_distribution(features_dict, output_dir, method_name)

    print(f"  Visualization analysis complete!")


# =============================================================================
# Plotting Functions
# =============================================================================

def plot_trajectory_comparison(
    gt_actions: np.ndarray,
    pred_actions: np.ndarray,
    task_id: int,
    instruction: str,
    output_dir: Path,
    method_name: str,
):
    """Plot GT vs Predicted trajectory for a single episode."""
    os.makedirs(output_dir, exist_ok=True)

    num_steps = len(gt_actions)
    time_steps = np.arange(num_steps)

    num_dims = gt_actions.shape[1]
    if num_dims == 7:
        dim_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']
    elif num_dims == 12:
        dim_names = ['L_sh_pan', 'L_sh_lift', 'L_elbow', 'L_wrist_f', 'L_wrist_r', 'L_grip',
                     'R_sh_pan', 'R_sh_lift', 'R_elbow', 'R_wrist_f', 'R_wrist_r', 'R_grip']
    else:
        dim_names = [f'dim_{i}' for i in range(num_dims)]

    # Compute errors
    errors = np.abs(gt_actions - pred_actions)
    mae = np.mean(errors)
    per_dim_mae = np.mean(errors, axis=0)

    # Create figure
    fig_height = max(14, num_dims * 2)
    fig, axes = plt.subplots(num_dims, 1, figsize=(8, fig_height))

    # Plot each dimension
    for dim in range(num_dims):
        ax = axes[dim]
        name = dim_names[dim] if dim < len(dim_names) else f'dim_{dim}'

        ax.plot(time_steps, gt_actions[:, dim], 'b-', label='GT', linewidth=1.5, alpha=0.8)
        ax.plot(time_steps, pred_actions[:, dim], 'r--', label='Pred', linewidth=1.5, alpha=0.8)
        ax.fill_between(time_steps, gt_actions[:, dim], pred_actions[:, dim], alpha=0.2, color='red')

        ax.set_ylabel(f'{name}\n(MAE:{per_dim_mae[dim]:.4f})', fontsize=9)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time Step', fontsize=10)

    # Title
    fig.suptitle(f'{method_name} - Task {task_id}: {instruction[:70]}...\n'
                 f'Steps: {num_steps} | MAE: {mae:.6f}', fontsize=10)
    plt.tight_layout()

    output_path = output_dir / f"task_{task_id:02d}_trajectory.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path


def plot_method_comparison_summary(all_results: List[dict], output_dir: Path):
    """Plot summary comparison of all methods."""
    os.makedirs(output_dir, exist_ok=True)

    # Sort by MAE
    sorted_results = sorted(all_results, key=lambda x: x['mae'])

    methods = [r['method'] for r in sorted_results]
    maes = [r['mae'] for r in sorted_results]
    utilizations = [r.get('top1_utilization', 0) for r in sorted_results]
    entropy_ratios = [r.get('entropy_ratio', 0) for r in sorted_results]

    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Plot 1: MAE comparison
    ax1 = axes[0]
    colors = ['green' if m in ['msrq', 'msrq_full', 'rvq_ema', 'rvq_commitment'] else 'steelblue' for m in methods]
    bars = ax1.barh(methods, maes, color=colors)
    ax1.set_xlabel('MAE (lower is better)')
    ax1.set_title('Reconstruction Error (MAE)')
    ax1.invert_yaxis()

    # Add value labels
    for bar, mae in zip(bars, maes):
        ax1.text(mae + 0.001, bar.get_y() + bar.get_height()/2, f'{mae:.4f}', va='center', fontsize=9)

    # Plot 2: Utilization comparison
    ax2 = axes[1]
    ax2.barh(methods, utilizations, color='orange')
    ax2.set_xlabel('Top-1 Utilization % (higher is better)')
    ax2.set_title('Codebook Utilization')
    ax2.invert_yaxis()

    # Plot 3: Entropy ratio
    ax3 = axes[2]
    ax3.barh(methods, entropy_ratios, color='teal')
    ax3.set_xlabel('Entropy Ratio % (higher is better)')
    ax3.set_title('Code Distribution Entropy')
    ax3.invert_yaxis()

    plt.suptitle('Ablation 1: Quantization Method Comparison (Consecutive Trajectory Evaluation)', fontsize=12)
    plt.tight_layout()

    output_path = output_dir / "method_comparison_summary.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved comparison summary: {output_path}")


# =============================================================================
# Main
# =============================================================================

ALL_METHODS = [
    # Discrete - Single Level
    'vqvae_gradient',
    'vqvae_ema',
    'simvq',
    'optvq',
    # Discrete - Multi Level (RVQ)
    'simrvq',
    'optrvq',
    'rvq_ema',
    'rvq_commitment',
    # Continuous
    'softvq',
    'softrvq',  # SoftVQ with residual structure (4 levels)
    'msrq_single',  # MSRQ single level (no residual)
    'msrq',
    'msrq_full',
]


def parse_args():
    parser = argparse.ArgumentParser(description="Test Stage 1 models with consecutive trajectory evaluation")

    parser.add_argument("--experiment_dir", type=str, required=True,
                        help="Path to experiment directory (ablation dir or single checkpoint dir)")
    parser.add_argument("--data_dir", type=str, default="datasets/modified_libero_rlds")
    parser.add_argument("--dataset_name", type=str, default="libero_spatial_no_noops")
    parser.add_argument("--data_format", type=str, default="rlds", choices=["rlds", "lerobot"],
                        help="Data format: rlds or lerobot")

    # Evaluation options
    parser.add_argument("--methods", type=str, nargs='+', default=None,
                        help="Specific methods to evaluate (default: all available)")
    parser.add_argument("--num_tasks", type=int, default=10,
                        help="Number of different tasks to plot")
    parser.add_argument("--max_episodes", type=int, default=None,
                        help="Maximum episodes for full evaluation (None = all)")
    parser.add_argument("--action_horizon", type=int, default=8)

    # Model config
    parser.add_argument("--action_dim", type=int, default=7)
    parser.add_argument("--code_dim", type=int, default=32)
    parser.add_argument("--num_codes", type=int, default=256)
    parser.add_argument("--num_levels", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)

    # Temperature clamp (must match training settings)
    parser.add_argument("--temperature_min", type=float, default=None,
                        help="Temperature lower bound (must match training)")
    parser.add_argument("--temperature_max", type=float, default=None,
                        help="Temperature upper bound (must match training)")

    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Robot platform
    parser.add_argument("--robot_platform", type=str, default=None,
                        choices=["LIBERO", "CALVIN", "BRIDGE", "ALOHA", "LEROBOT"],
                        help="Robot platform (auto-detected from dataset_name if not specified)")

    # Data split
    parser.add_argument("--split", type=str, default="train",
                        help="Dataset split to evaluate on (default: train)")

    return parser.parse_args()


def main():
    args = parse_args()

    experiment_dir = Path(args.experiment_dir)
    if not experiment_dir.exists():
        print(f"Error: Experiment directory not found: {experiment_dir}")
        return

    device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"Data format: {args.data_format}")

    # Auto-detect config from checkpoint dir
    config_path = experiment_dir / 'config.json'
    if config_path.exists():
        with open(config_path) as f:
            ckpt_config = json.load(f)
        print(f"Found config.json: {ckpt_config}")
        # Auto-set action_dim from checkpoint config
        if 'action_dim' in ckpt_config and args.action_dim == 7:
            args.action_dim = ckpt_config['action_dim']
            print(f"  Auto-set action_dim={args.action_dim} from config.json")

    # Determine which methods to evaluate
    # Check if this is a single checkpoint dir (has best.pt directly)
    is_single_checkpoint = (experiment_dir / 'best.pt').exists() or (experiment_dir / 'final.pt').exists()

    if is_single_checkpoint:
        # Single checkpoint dir: read method from config.json or default to msrq
        method_name = ckpt_config.get('method', 'msrq') if config_path.exists() else 'msrq'
        methods_to_test = [method_name]
        print(f"\nSingle checkpoint mode: {method_name}")
    else:
        # Ablation experiment dir with sub-method dirs
        available_methods = []
        for method in ALL_METHODS:
            method_dir = experiment_dir / method
            if method_dir.exists():
                if (method_dir / 'best.pt').exists() or (method_dir / 'final.pt').exists():
                    available_methods.append(method)

        if args.methods:
            methods_to_test = [m for m in args.methods if m in available_methods]
            missing = [m for m in args.methods if m not in available_methods]
            if missing:
                print(f"Warning: Methods not found: {missing}")
        else:
            methods_to_test = available_methods

    print(f"\nMethods to evaluate: {methods_to_test}")

    # Load evaluation data
    print("\n" + "="*60)
    print("Loading evaluation data (consecutive trajectories)")
    print("="*60)

    if args.data_format == 'lerobot':
        plot_episodes = load_episodes_per_task_from_lerobot(
            args.data_dir, num_tasks=args.num_tasks, episodes_per_task=1,
        )
        print(f"\nLoading all episodes for full evaluation...")
        all_episodes = load_all_episodes_from_lerobot(args.data_dir, max_episodes=args.max_episodes)
    else:
        robot_platform = _detect_robot_platform(args.dataset_name, args.robot_platform)
        print(f"Robot platform: {robot_platform}")

        plot_episodes = load_episodes_per_task(
            args.data_dir, args.dataset_name,
            num_tasks=args.num_tasks, episodes_per_task=1,
            robot_platform=robot_platform, split=args.split,
        )

        print(f"\nLoading all episodes for full evaluation (split={args.split})...")
        all_episodes = load_all_episodes(args.data_dir, args.dataset_name, max_episodes=args.max_episodes, robot_platform=robot_platform, split=args.split)

    # Create output directory for results
    eval_output_dir = experiment_dir / "trajectory_evaluation_test"
    eval_output_dir.mkdir(exist_ok=True)

    # Results collection
    all_results = []

    # Evaluate each method
    for method in methods_to_test:
        print(f"\n{'='*60}")
        print(f"Evaluating: {method}")
        print(f"{'='*60}")

        if is_single_checkpoint:
            method_dir = experiment_dir
        else:
            method_dir = experiment_dir / method
        method_output_dir = eval_output_dir / method
        method_output_dir.mkdir(exist_ok=True)

        # Find checkpoint
        checkpoint_path = method_dir / 'best.pt'
        if not checkpoint_path.exists():
            checkpoint_path = method_dir / 'final.pt'

        if not checkpoint_path.exists():
            print(f"  Warning: No checkpoint found for {method}, skipping")
            continue

        # Create model
        quantizer_config = {
            'num_codes': args.num_codes,
            'code_dim': args.code_dim,
            'num_levels': args.num_levels,
            'temperature_min': args.temperature_min,
            'temperature_max': args.temperature_max,
        }
        quantizer = create_quantizer(method, quantizer_config)

        model = Ablation1Model(
            quantizer=quantizer,
            action_dim=args.action_dim,
            code_dim=args.code_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
        ).to(device)

        # Load checkpoint
        print(f"  Loading checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)

        # Handle DDP wrapped state dict
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict)
        model.eval()

        # Debug: Check encoder parameters
        if hasattr(model.encoder, 'scale'):
            print(f"  Debug: encoder.scale = {model.encoder.scale.item():.6f}")

        # Debug: Check quantizer parameters (temperature, level_scales)
        if hasattr(model.quantizer, 'get_temperature'):
            temps = [model.quantizer.get_temperature(l).item() for l in range(model.quantizer.num_levels)]
            print(f"  Debug: temperatures = {[f'{t:.4f}' for t in temps]}")
        elif hasattr(model.quantizer, 'temperature'):
            # SoftVQ has single temperature
            temp = model.quantizer.temperature.item() if hasattr(model.quantizer.temperature, 'item') else model.quantizer.temperature
            print(f"  Debug: temperature = {temp:.4f}")
        if hasattr(model.quantizer, 'level_scales') and model.quantizer.level_scales is not None:
            scales = [model.quantizer.level_scales[l].item() for l in range(model.quantizer.num_levels)]
            print(f"  Debug: level_scales = {[f'{s:.4f}' for s in scales]}")

        # Evaluate on all episodes (consecutive trajectories)
        print(f"  Evaluating on {len(all_episodes)} episodes (consecutive trajectories)...")
        metrics = evaluate_all_episodes(model, all_episodes, args.action_horizon, device)

        # Also evaluate with shuffled batches (like training evaluation)
        print(f"  Evaluating with shuffled batches (for comparison with training eval)...")
        shuffled_metrics = evaluate_shuffled_batches(model, all_episodes, args.action_horizon, device)
        metrics['shuffled_mae'] = shuffled_metrics['shuffled_mae']

        # Compute utilization metrics
        print(f"  Computing utilization metrics...")
        util_metrics = compute_utilization_metrics(model, all_episodes, args.action_horizon, device)
        metrics.update(util_metrics)

        # Generate trajectory plots for sample tasks
        print(f"  Generating trajectory plots for {len(plot_episodes)} tasks...")
        for ep in plot_episodes:
            task_id = ep.get('task_id', ep.get('episode_id', 0))
            gt_actions = ep['actions']
            pred_actions = test_continuous_episode(model, gt_actions, args.action_horizon, device)

            plot_trajectory_comparison(
                gt_actions, pred_actions,
                task_id, ep['instruction'],
                method_output_dir, method
            )

        # Run visualization analysis
        visualization_dir = eval_output_dir / "visualization_analysis" / method
        visualization_dir.mkdir(parents=True, exist_ok=True)
        run_visualization_analysis(model, all_episodes, args.action_horizon, device, visualization_dir, method)

        # Add method name to results
        metrics['method'] = method

        # Print summary
        print(f"\n  Results for {method}:")
        print(f"    MAE↓:  {metrics['mae']:.6f}")
        print(f"    RMSE:  {metrics['rmse']:.6f}")
        print(f"    Regional - Begin: {metrics['begin_mae']:.4f}, Middle: {metrics['middle_mae']:.4f}, End: {metrics['end_mae']:.4f}")
        print(f"    --- Utilization (aggregated) ---")
        if 'top1_argmax_utilization' in metrics:
            print(f"    Top-1†: {metrics['top1_argmax_utilization']:.1f}%")
        if 'entropy_ratio' in metrics:
            print(f"    Ent.‡:  {metrics['entropy_ratio']:.1f}%")
        if 'effective_count' in metrics:
            print(f"    Eff.:   {metrics['effective_count']:.1f}")

        # Save method-specific metrics
        with open(method_output_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        all_results.append(metrics)

    # Save combined results table
    print(f"\n{'='*60}")
    print("FINAL RESULTS (Consecutive Trajectory Evaluation)")
    print(f"{'='*60}")

    print(f"\n{'Method':<18} {'Top-1†':>8} {'Ent.‡':>8} {'Eff.':>8} {'MAE↓':>10} {'∆-MAE§':>10}")
    print("-" * 80)

    for r in sorted(all_results, key=lambda x: x['mae']):
        delta_mae_str = f"{r['delta_mae']:.6f}" if 'delta_mae' in r else "N/A"
        print(f"{r['method']:<18} {r.get('top1_argmax_utilization', 0):>7.1f}% "
              f"{r.get('entropy_ratio', 0):>7.1f}% {r.get('effective_count', 0):>8.1f} "
              f"{r['mae']:>10.6f} {delta_mae_str:>10}")

    print("-" * 80)
    print("† Top-1: unique codes selected by argmax")
    print("‡ Ent.: entropy ratio (H/log K × 100%)")
    print("Eff.: effective count = exp(H)")
    print("§ ∆-MAE: |shuffled_mae - mae|, temporal consistency (lower = better)")

    # Compute delta_mae for all results
    for r in all_results:
        if 'shuffled_mae' in r and 'mae' in r:
            r['delta_mae'] = abs(r['shuffled_mae'] - r['mae'])

    # Save results table
    results_table_path = eval_output_dir / 'results_table.json'
    with open(results_table_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {results_table_path}")

    # Generate comparison plot
    plot_method_comparison_summary(all_results, eval_output_dir)

    print(f"\nAll outputs saved to: {eval_output_dir}")


if __name__ == "__main__":
    main()

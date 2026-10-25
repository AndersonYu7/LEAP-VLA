#!/usr/bin/env python3
"""
Ablation 1: Quantization Method Comparison
==========================================

This script trains and evaluates different quantization methods
while keeping the encoder/decoder architecture fixed (BiCT: CNN + Transformer).

All methods use:
- Encoder: 2-layer CNN + Bidirectional Transformer (BiCT)
- Decoder: Bidirectional Transformer + 2-layer CNN (BiCT)
- Dataset: LIBERO-Spatial
- Training steps: 10K

Changelog:
- 2026/01/30: MSRQ initial temperature 1.0 → 0.1 (align with ablation2)
- 2026/01/30: LR scheduler CosineAnnealingLR → OneCycleLR with 1000-step warmup (align with ablation2)
  Reason: τ=0.1 makes softmax very peaked at init; without warmup the large initial lr
  causes encoder.scale and level_scales to converge to bad local optima (MAE 0.074 vs 0.0016).

Methods compared:
- Discrete:
    - VQ-VAE (gradient) [NeurIPS'17]
    - VQ-VAE (EMA) [NeurIPS'17]
    - VQ-VAE-2 [NeurIPS'19]
    - SimVQ [ICCV'25]
    - SimRVQ (4L)
    - RVQ-VAE (4L, EMA) [TASLP'21]
    - RVQ-VAE (4L, commit) [NeurIPS'17]
- Continuous:
    - SoftVQ [CVPR'25]
    - MSRQ (ours) - L1 reconstruction + entropy_loss
    - MSRQ_full (ours) - with FULL Stage 1 settings:
        L1 + motion_loss(0.1) + code_balance_loss(0.3) + entropy_loss
GitHub References:
- VQ-VAE: https://github.com/ritheshkumar95/pytorch-vqvae
- VQ-VAE-2: https://github.com/rosinality/vq-vae-2-pytorch
- RVQ/SoundStream: https://github.com/lucidrains/vector-quantize-pytorch
- SimVQ: https://github.com/youngsheen/SimVQ
- SoftVQ-VAE: https://github.com/Hhhhhhao/continuous_tokenizer

Usage:
    # Train a single method (uses RLDS dataset, same as Stage 1)
    python scripts/ablation1_quantization.py \
        --method msrq \
        --data_root_dir /data/rlds \
        --dataset_name libero_spatial_no_noops \
        --max_steps 10000

    # Train all methods sequentially
    python scripts/ablation1_quantization.py \
        --method all \
        --data_root_dir /data/rlds \
        --dataset_name libero_spatial_no_noops \
        --max_steps 10000

    # Evaluate only (load from checkpoint)
    python scripts/ablation1_quantization.py \
        --method msrq \
        --eval_only \
        --checkpoint_path outputs/ablation1_experiment/msrq/best.pt
"""

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.utils.data import DataLoader, Dataset, DistributedSampler
import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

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
# Fixed Encoder/Decoder Architecture (BiCT: CNN + Transformer)
# =============================================================================

class ActionEncoder(nn.Module):
    """
    BiCT Encoder: CNN (local) + Bidirectional Transformer (global).
    (Same architecture as the Stage-1 ActionEncoder)

    Architecture:
        actions (B, T, D) -> CNN+GroupNorm -> pos_embed -> Transformer(Pre-LN) -> proj -> [center] -> z_e

    Key: Bidirectional attention gives ALL positions full context.
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,  # Match Stage 1: 512
        num_layers: int = 4,    # Match Stage 1: 4
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,  # Match original: 512
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        # Local encoder: 1D CNN with GroupNorm (same as the Stage-1 ActionEncoder)
        self.local_encoder = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )

        # Positional embedding (max 512 timesteps like original)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Global encoder: Bidirectional Transformer with Pre-LN (norm_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-LN for stability (matches original)
        )
        self.global_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, code_dim)

        # Learnable scale
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: (B, T, action_dim)
        Returns:
            z_e: (B, T, code_dim) - with global context
        """
        B, T, _ = actions.shape

        # Stage 1: Local encoding with CNN
        x = actions.transpose(1, 2)      # (B, action_dim, T)
        x = self.local_encoder(x)        # (B, hidden_dim, T)
        x = x.transpose(1, 2)            # (B, T, hidden_dim)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Stage 2: Global context with Bidirectional Transformer
        x = self.global_encoder(x)       # (B, T, hidden_dim)

        # Stage 3: Project to code_dim
        z_e = self.output_proj(x)        # (B, T, code_dim)

        # Learnable scale
        z_e = z_e * self.scale

        return z_e


class ActionDecoder(nn.Module):
    """
    BiCT Decoder: Bidirectional Transformer (global) + CNN (local).
    (Same architecture as the Stage-1 ActionDecoder)

    Architecture:
        z_q (B, T, code_dim) -> proj -> pos_embed -> Transformer(Pre-LN) -> CNN+GroupNorm -> actions
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,  # Match Stage 1: 512
        num_layers: int = 4,    # Match Stage 1: 4
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,  # Match original: 512
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(code_dim, hidden_dim)

        # Positional embedding (max 512 timesteps like original)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Global decoder: Bidirectional Transformer with Pre-LN
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-LN for stability (matches original)
        )
        self.global_decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)

        # Local decoder: 1D CNN with GroupNorm (matches original style)
        self.local_decoder = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, action_dim, kernel_size=3, padding=1, padding_mode="replicate"),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_q: (B, T, code_dim)
        Returns:
            actions_pred: (B, T, action_dim)
        """
        B, T, _ = z_q.shape

        # Project to hidden
        x = self.input_proj(z_q)         # (B, T, hidden_dim)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Global context with Bidirectional Transformer
        x = self.global_decoder(x)       # (B, T, hidden_dim)

        # Local refinement with CNN
        x = x.transpose(1, 2)            # (B, hidden_dim, T)
        x = self.local_decoder(x)        # (B, action_dim, T)
        actions_pred = x.transpose(1, 2) # (B, T, action_dim)

        return actions_pred


# =============================================================================
# Loss Functions (same as Stage 1)
# =============================================================================

def motion_consistency_loss(pred_actions: torch.Tensor, gt_actions: torch.Tensor) -> torch.Tensor:
    """
    Motion Consistency Loss: Match velocity and acceleration, not just position.
    (Same as the Stage-1 training pipeline)

    This loss encourages smooth trajectories by penalizing differences in:
    - Velocity (1st derivative): How fast each joint is moving
    - Acceleration (2nd derivative): How smoothly the motion changes

    Args:
        pred_actions: (B, T, D) predicted action sequence
        gt_actions: (B, T, D) ground truth action sequence

    Returns:
        Scalar loss value
    """
    # Velocity (1st derivative): difference between consecutive timesteps
    pred_vel = pred_actions[:, 1:, :] - pred_actions[:, :-1, :]
    gt_vel = gt_actions[:, 1:, :] - gt_actions[:, :-1, :]
    vel_loss = F.l1_loss(pred_vel, gt_vel)

    # Acceleration (2nd derivative): difference of velocities
    pred_acc = pred_vel[:, 1:, :] - pred_vel[:, :-1, :]
    gt_acc = gt_vel[:, 1:, :] - gt_vel[:, :-1, :]
    acc_loss = F.l1_loss(pred_acc, gt_acc)

    # Combine: velocity is more important than acceleration
    return vel_loss + 0.5 * acc_loss


def code_balancing_loss(soft_probs: torch.Tensor, level_weights: list = None) -> torch.Tensor:
    """
    Code Balancing Loss: Encourage uniform codebook usage across ALL RVQ levels.
    (Same as the Stage-1 training pipeline)

    IMPORTANT: This version uses soft_probs (from softmax) which HAS GRADIENTS!
    The old version using hard indices had NO gradients and didn't affect training.

    This loss maximizes entropy of code usage distribution, promoting uniform utilization.

    Why it helps:
        - Prevents codebook collapse (only few codes being used)
        - Improves reconstruction quality by utilizing full codebook capacity
        - Level 0 gets higher weight since it tends to have lower utilization

    Args:
        soft_probs: (B, T, num_levels, num_codes) - Soft assignment probabilities
                    This is softmax(-dist2 / temperature) and HAS GRADIENTS!
        level_weights: Optional list of weights per level (default: [2.0, 1.0, 0.5, 0.25, ...])
                      Higher weight for Level 0 since it tends to collapse more

    Returns:
        Scalar loss value (weighted average across all levels)
    """
    B, T, num_levels, num_codes = soft_probs.shape

    # Default level weights: higher for earlier levels (more prone to collapse)
    if level_weights is None:
        level_weights = [2.0 / (2 ** level) for level in range(num_levels)]
        # e.g., [2.0, 1.0, 0.5, 0.25] for 4 levels

    total_loss = 0.0
    total_weight = 0.0

    for level in range(num_levels):
        # Get soft probs for this level: (B, T, num_codes)
        level_probs = soft_probs[:, :, level, :]

        # Average usage probability per code across batch and time
        # This is differentiable!
        avg_probs = level_probs.mean(dim=[0, 1])  # (num_codes,)

        # Entropy maximization loss
        # Higher entropy = more uniform distribution = better
        # Loss = 1 - (entropy / max_entropy)
        entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-8))
        max_entropy = torch.log(torch.tensor(num_codes, dtype=torch.float32, device=avg_probs.device))

        # Normalize to [0, 1] range
        level_loss = 1.0 - (entropy / max_entropy)

        weight = level_weights[level] if level < len(level_weights) else level_weights[-1]
        total_loss += weight * level_loss
        total_weight += weight

    return total_loss / total_weight


# =============================================================================
# Combined Model: Encoder + Quantizer + Decoder
# =============================================================================

class Ablation1Model(nn.Module):
    """
    Complete model for Ablation 1: Encoder + Quantizer + Decoder.

    The encoder and decoder are fixed (BiCT architecture).
    Only the quantizer varies between methods.
    """

    def __init__(
        self,
        quantizer: BaseQuantizer,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,   # Match Stage 1
        num_layers: int = 4,     # Match Stage 1
        num_heads: int = 8,      # Match Stage 1
        use_full_stage1_loss: bool = False,  # Use L1 + motion_loss + code_balance (like Stage 1)
        motion_loss_weight: float = 0.1,     # Stage 1 default
        code_balancing_loss_weight: float = 0.3,  # Stage 1 default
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

    def forward(
        self,
        actions: torch.Tensor,
        return_metrics: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass: encode -> quantize -> decode.

        Args:
            actions: (B, T, action_dim) ground truth actions
            return_metrics: Whether to compute utilization metrics

        Returns:
            Dictionary with:
            - actions_pred: (B, T, action_dim) reconstructed actions
            - z_e: (B, T, code_dim) encoder output
            - z_q: (B, T, code_dim) quantized output
            - quantizer_output: Full QuantizerOutput
            - metrics: Optional utilization metrics
        """
        # Encode
        z_e = self.encoder(actions)

        # Quantize
        q_output = self.quantizer(z_e)

        # Decode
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

    def compute_loss(
        self,
        actions: torch.Tensor,
        output: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total loss.

        Args:
            actions: (B, T, action_dim) ground truth
            output: Output from forward()

        Returns:
            total_loss: Scalar loss
            loss_dict: Dictionary of individual losses

        Loss modes:
            - Default: L1 reconstruction + quantizer losses (aux_loss)
            - Full Stage 1 (use_full_stage1_loss=True):
              L1 + motion_loss(0.1) + code_balance_loss(0.3) + aux_loss
              Exactly matches Stage 1 training!
        """
        # Reconstruction loss - always use L1 (same as Stage 1)
        recon_loss = F.l1_loss(output['actions_pred'], actions)

        # Motion consistency loss (only for full Stage 1 mode)
        motion_loss = torch.tensor(0.0, device=recon_loss.device)
        if self.use_full_stage1_loss:
            motion_loss = motion_consistency_loss(output['actions_pred'], actions)

        # Code balancing loss (only for full Stage 1 mode)
        # Uses attention_weights (soft_probs) from quantizer for differentiable loss
        cb_loss = torch.tensor(0.0, device=recon_loss.device)
        if self.use_full_stage1_loss:
            q_output = output['quantizer_output']
            # attention_weights shape: (B, T, L, K) for multi-level quantizers
            if q_output.attention_weights is not None:
                attn_weights = q_output.attention_weights
                # Ensure shape is (B, T, L, K) - some quantizers may have (B, T, K)
                if attn_weights.dim() == 3:
                    # Single level: (B, T, K) -> (B, T, 1, K)
                    attn_weights = attn_weights.unsqueeze(2)
                cb_loss = code_balancing_loss(attn_weights)

        # Quantizer-specific losses
        q_output = output['quantizer_output']
        commitment_loss = q_output.commitment_loss
        codebook_loss = q_output.codebook_loss

        # Get quantizer's internal loss if any (e.g., entropy loss for MSRQ)
        # This loss should be a Tensor for proper gradient flow
        aux_loss_tensor = torch.tensor(0.0, device=recon_loss.device)
        aux_loss_value = 0.0
        if q_output.aux_info and 'total_loss' in q_output.aux_info:
            aux_loss = q_output.aux_info['total_loss']
            if isinstance(aux_loss, torch.Tensor):
                aux_loss_tensor = aux_loss
                aux_loss_value = aux_loss.item()
            else:
                aux_loss_value = float(aux_loss)
                aux_loss_tensor = torch.tensor(aux_loss_value, device=recon_loss.device)

        # Total loss = recon_loss + quantizer losses
        # This matches original Stage 1: total = vq_loss + reconstruction_loss
        total_loss = recon_loss

        # Add motion loss (only for full Stage 1 mode)
        if self.use_full_stage1_loss:
            total_loss = total_loss + self.motion_loss_weight * motion_loss

        # Add code balancing loss (only for full Stage 1 mode)
        if self.use_full_stage1_loss:
            total_loss = total_loss + self.code_balancing_loss_weight * cb_loss

        # Add commitment loss (for VQ-VAE style methods)
        if isinstance(commitment_loss, (int, float)) and commitment_loss > 0:
            total_loss = total_loss + self.quantizer.commitment_weight * commitment_loss

        # Add codebook loss (for gradient-based VQ)
        if isinstance(codebook_loss, (int, float)) and codebook_loss > 0:
            total_loss = total_loss + codebook_loss

        # Add aux loss (entropy regularization for MSRQ, etc.)
        # Always add aux_loss_tensor - it's 0.0 if not applicable
        total_loss = total_loss + aux_loss_tensor

        loss_dict = {
            'total': total_loss.item(),
            'recon': recon_loss.item(),
            'motion': motion_loss.item() if isinstance(motion_loss, torch.Tensor) else 0.0,
            'code_balance': cb_loss.item() if isinstance(cb_loss, torch.Tensor) else 0.0,
            'commitment': commitment_loss if isinstance(commitment_loss, (int, float)) else 0.0,
            'codebook': codebook_loss if isinstance(codebook_loss, (int, float)) else 0.0,
            'aux': aux_loss_value,
        }

        return total_loss, loss_dict


# =============================================================================
# Dataset - Exactly same as Stage 1
# =============================================================================

class CachedActionsDataset(Dataset):
    """
    Lightweight dataset for Stage 1 VQ-VAE training.
    (Same as the Stage-1 training pipeline for consistency)

    Stage 1 only needs GT actions (no images, no text), so we pre-cache all
    actions from the RLDS dataset to avoid expensive image decoding on every
    iteration.
    """

    def __init__(self, cached_actions: list, action_horizon: int = 8):
        """
        Args:
            cached_actions: List of action tensors, each (T, action_dim)
            action_horizon: Number of timesteps per sample
        """
        self.actions = cached_actions
        self.action_horizon = action_horizon

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        actions = self.actions[idx]

        # Ensure correct shape (T, action_dim)
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions).float()

        # Pad or truncate to action_horizon
        T = self.action_horizon
        if actions.shape[0] > T:
            actions = actions[:T]
        elif actions.shape[0] < T:
            # Repeat last action for padding
            pad_size = T - actions.shape[0]
            last_action = actions[-1:].expand(pad_size, -1)
            actions = torch.cat([actions, last_action], dim=0)

        return {"actions": actions}


def cache_actions_from_rlds(
    data_root_dir: Path,
    dataset_name: str,
    max_samples: int = None,
    world_size: int = 1,
    rank: int = 0,
) -> list:
    """
    Cache actions from RLDS dataset (same as Stage 1).
    (Same as the Stage-1 training pipeline for consistency)

    Args:
        data_root_dir: Root directory containing RLDS datasets
        dataset_name: Name of the dataset
        max_samples: Maximum samples to cache (None = all)
        world_size: Number of DDP processes
        rank: Current process rank

    Returns:
        List of action arrays
    """
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')  # Use CPU for data loading

    from leap.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
    from leap.vla.datasets.rlds import make_interleaved_dataset
    from leap.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE, NUM_ACTIONS_CHUNK

    if rank == 0:
        print(f"\n[cache_actions_from_rlds] Caching actions from {dataset_name}...")
        print("    This is a one-time cost. Training will be MUCH faster after caching.\n")

    # Configure RLDS with minimal image processing (same as Stage 1)
    if dataset_name in OXE_NAMED_MIXTURES:
        mixture_spec = OXE_NAMED_MIXTURES[dataset_name]
    else:
        mixture_spec = [(dataset_name, 1.0)]

    per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
        data_root_dir,
        mixture_spec,
        load_camera_views=("primary",),  # Minimal - still need one view for RLDS
        load_depth=False,
        load_proprio=False,  # Don't need proprio
        load_language=False,  # Don't need language
        action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
    )

    rlds_config = dict(
        traj_transform_kwargs=dict(
            window_size=1,
            future_action_window_size=NUM_ACTIONS_CHUNK - 1,
            skip_unlabeled=False,
            goal_relabeling_strategy="uniform",
        ),
        frame_transform_kwargs=dict(
            resize_size=(64, 64),  # Smallest possible to minimize image overhead
            num_parallel_calls=16,
        ),
        dataset_kwargs_list=per_dataset_kwargs,
        shuffle_buffer_size=10000,
        sample_weights=weights,
        balance_weights=True,
        traj_transform_threads=len(mixture_spec),
        traj_read_threads=len(mixture_spec),
        train=True,
    )

    dataset, dataset_length, _ = make_interleaved_dataset(**rlds_config)

    # Apply DDP sharding
    if world_size > 1:
        dataset = dataset.shard(num_shards=world_size, index=rank)
        dataset_length = dataset_length // world_size

    # Determine how many samples to cache
    if max_samples is not None:
        num_to_cache = min(max_samples, dataset_length)
    else:
        num_to_cache = dataset_length

    # Cache actions
    cached_actions = []
    pbar = tqdm.tqdm(
        dataset.as_numpy_iterator(),
        total=num_to_cache,
        desc=f"[Rank {rank}] Caching actions",
        disable=(rank != 0),  # Only show progress on rank 0
    )

    for i, rlds_batch in enumerate(pbar):
        if i >= num_to_cache:
            break

        # Extract actions only (skip images entirely)
        actions = rlds_batch["action"]  # (T, action_dim)
        cached_actions.append(actions.copy())  # Copy to avoid TF memory issues

        if (i + 1) % 10000 == 0 and rank == 0:
            print(f"    Cached {i + 1}/{num_to_cache} samples...")

    if rank == 0:
        print(f"[Rank {rank}] Cached {len(cached_actions)} samples")
        print(f"    Memory: ~{len(cached_actions) * 8 * 7 * 4 / 1024 / 1024:.1f} MB")

    return cached_actions


# =============================================================================
# Quantizer Factory
# =============================================================================

def create_quantizer(method: str, config: dict) -> BaseQuantizer:
    """
    Create a quantizer by method name.

    Args:
        method: Quantizer method name
        config: Quantizer configuration

    Returns:
        BaseQuantizer instance
    """
    num_codes = config.get('num_codes', 256)
    code_dim = config.get('code_dim', 32)
    num_levels = config.get('num_levels', 4)
    commitment_weight = config.get('commitment_weight', 0.25)
    temperature = config.get('temperature', 0.1)
    temperature_min = config.get('temperature_min', None)
    temperature_max = config.get('temperature_max', None)

    method = method.lower().replace('-', '_').replace(' ', '_')

    if method == 'vqvae_gradient' or method == 'vq_vae_gradient':
        return VQVAEGradient(
            num_codes=num_codes,
            code_dim=code_dim,
            commitment_weight=commitment_weight,
        )
    elif method == 'vqvae_ema' or method == 'vq_vae_ema':
        return VQVAEEMA(
            num_codes=num_codes,
            code_dim=code_dim,
            commitment_weight=commitment_weight,
        )
    elif method == 'simvq':
        return SimVQ(
            num_codes=num_codes,
            code_dim=code_dim,
            beta=commitment_weight,
            legacy=False,  # Use modern loss formulation
        )
    elif method == 'optvq':
        # Original OptVQ: discrete, Sinkhorn for index selection
        return OptVQ(
            num_codes=num_codes,
            code_dim=code_dim,
            beta=commitment_weight,
            epsilon=10.0,  # Original default
            n_iters=5,
            normalize_mode="all",
            use_prob=True,
        )
    elif method == 'optrvq':
        # OptRVQ: OptVQ with residual structure (4 levels)
        return OptRVQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            beta=commitment_weight,
            epsilon=10.0,
            n_iters=5,
            normalize_mode="all",
            use_prob=True,
        )
    elif method == 'simrvq' or method == 'simrvq_4l':
        return SimRVQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            beta=commitment_weight,
            legacy=False,
        )
    elif method == 'rvq_ema' or method == 'rvq_vae_ema':
        return RVQEMA(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )
    elif method == 'rvq_commitment' or method == 'rvq_vae_commit':
        return RVQCommitment(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )
    elif method == 'softvq':
        return SoftVQ(
            num_codes=num_codes,
            code_dim=code_dim,
            commitment_weight=commitment_weight,
            temperature=0.07,  # SoftVQ default (fixed temperature)
        )
    elif method == 'softrvq':
        # SoftRVQ: SoftVQ with residual structure (4 levels)
        # Uses L2 norm + cosine similarity, fixed temperature (0.07)
        return SoftRVQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            temperature=0.07,  # Fixed temperature like SoftVQ
        )
    elif method == 'msrq_single':
        # MSRQ with single level (no residual structure)
        return MSRQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            temperature=temperature,
            learnable_temperature=True,
            learnable_scales=True,
            entropy_reg_weight=1.0,
            temperature_min=temperature_min,
            temperature_max=temperature_max,
        )
    elif method == 'msrq':
        return MSRQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            temperature=temperature,
            learnable_temperature=True,
            learnable_scales=True,
            entropy_reg_weight=1.0,  # Match Stage 1 vq_loss weight
            temperature_min=temperature_min,
            temperature_max=temperature_max,
        )
    elif method == 'msrq_full':
        # MSRQ with full Stage 1 settings
        # Same quantizer, but compute_loss will use L1 + motion_loss
        return MSRQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            temperature=temperature,
            learnable_temperature=True,
            learnable_scales=True,
            entropy_reg_weight=1.0,  # Match Stage 1 vq_loss weight
            temperature_min=temperature_min,
            temperature_max=temperature_max,
        )
    else:
        raise ValueError(f"Unknown quantizer method: {method}")


# =============================================================================
# Training
# =============================================================================

def train_loop(
    model: Ablation1Model,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    device: torch.device,
    max_steps: int,
    eval_interval: int,
    save_interval: int,
    method_dir: Path,
    is_main: bool = True,
    is_distributed: bool = False,
    use_full_stage1_loss: bool = False,
) -> float:
    """
    Main training loop with step-based progress.

    Returns:
        best_mae: Best MAE achieved during training
    """
    model.train()

    # Get the unwrapped model for compute_loss (DDP wraps the model)
    model_unwrapped = model.module if is_distributed else model

    steps_per_epoch = len(dataloader)
    global_step = 0
    best_mae = float('inf')

    # Create infinite data iterator
    def infinite_loader():
        while True:
            for batch in dataloader:
                yield batch

    data_iter = infinite_loader()

    # Single progress bar for all steps
    pbar = tqdm.tqdm(range(max_steps), desc="Training", disable=not is_main)

    for step in pbar:
        batch = next(data_iter)
        actions = batch['actions'].to(device)

        # Forward
        output = model(actions)

        # Compute loss (use unwrapped model for custom methods)
        loss, loss_dict = model_unwrapped.compute_loss(actions, output)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if scheduler:
            scheduler.step()

        global_step = step + 1

        # Calculate current epoch as decimal (e.g., 1.4 epochs)
        current_epoch = global_step / steps_per_epoch

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss_dict['total']:.4f}",
            'recon': f"{loss_dict['recon']:.4f}",
            'epoch': f"{current_epoch:.2f}",
        })

        # Evaluate periodically
        if is_main and global_step % eval_interval == 0:
            model_to_eval = model.module if is_distributed else model
            metrics = evaluate(model_to_eval, dataloader, device)
            print(f"  Eval @ step {global_step}: MAE={metrics['mae']:.4f}, Top1={metrics.get('top1_utilization', 0):.1f}%")

            if metrics['mae'] < best_mae:
                best_mae = metrics['mae']
                torch.save(model_to_eval.state_dict(), method_dir / 'best.pt')
                print(f"  ✓ Saved best model (MAE={best_mae:.4f})")

            model.train()  # Back to training mode

        # Save checkpoint periodically
        if is_main and global_step % save_interval == 0:
            model_to_save = model.module if is_distributed else model
            torch.save({
                'model': model_to_save.state_dict(),
                'optimizer': optimizer.state_dict(),
                'step': global_step,
            }, method_dir / f'checkpoint-{global_step}.pt')

    # Final save
    if is_main:
        model_to_save = model.module if is_distributed else model
        torch.save(model_to_save.state_dict(), method_dir / 'final.pt')

    return best_mae


@torch.no_grad()
def evaluate(
    model: Ablation1Model,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model and compute metrics."""
    model.eval()

    total_mae = 0.0
    total_mse = 0.0
    total_samples = 0
    all_metrics = []

    # For delta-MAE (smoothness)
    all_actions_pred = []
    all_actions_gt = []

    for batch in tqdm.tqdm(dataloader, desc="Evaluating"):
        actions = batch['actions'].to(device)
        B = actions.shape[0]

        output = model(actions, return_metrics=True)
        actions_pred = output['actions_pred']

        # MAE and MSE
        mae = F.l1_loss(actions_pred, actions, reduction='sum').item()
        mse = F.mse_loss(actions_pred, actions, reduction='sum').item()

        total_mae += mae
        total_mse += mse
        total_samples += B * actions.shape[1] * actions.shape[2]

        # Collect metrics
        if 'metrics' in output:
            all_metrics.append(output['metrics'])

        # Collect for delta-MAE
        all_actions_pred.append(actions_pred.cpu())
        all_actions_gt.append(actions.cpu())

    # Average metrics
    avg_mae = total_mae / total_samples
    avg_mse = total_mse / total_samples

    # Compute delta-MAE (temporal smoothness)
    all_pred = torch.cat(all_actions_pred, dim=0)  # (N, T, D)
    all_gt = torch.cat(all_actions_gt, dim=0)

    # Delta = difference between consecutive timesteps
    delta_pred = all_pred[:, 1:] - all_pred[:, :-1]  # (N, T-1, D)
    delta_gt = all_gt[:, 1:] - all_gt[:, :-1]
    delta_mae = F.l1_loss(delta_pred, delta_gt).item()

    # Aggregate utilization metrics
    result = {
        'mae': avg_mae,
        'mse': avg_mse,
        'rmse': math.sqrt(avg_mse),
        'delta_mae': delta_mae,
    }

    if all_metrics:
        # Average utilization metrics
        for key in all_metrics[0].keys():
            values = [m[key] for m in all_metrics if key in m]
            if values:
                avg_val = sum(values) / len(values)
                # Convert Tensor to Python scalar if needed
                if isinstance(avg_val, torch.Tensor):
                    avg_val = avg_val.item()
                result[key] = avg_val

    # Ensure all values are JSON serializable (convert any remaining Tensors)
    for key, val in result.items():
        if isinstance(val, torch.Tensor):
            result[key] = val.item()

    return result


# =============================================================================
# Consecutive Trajectory Evaluation (same as test_ablation1_models.py)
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
    """
    actions = actions.copy()
    gripper = actions[..., -1:]
    gripper = np.clip(gripper, 0, 1)
    actions[..., -1:] = gripper
    return actions


def _detect_robot_platform(dataset_name, robot_platform=None):
    """Auto-detect robot platform from dataset name."""
    if robot_platform is not None:
        return robot_platform
    name = dataset_name.lower()
    if 'calvin' in name:
        return "CALVIN"
    elif 'libero' in name:
        return "LIBERO"
    elif 'aloha' in name:
        return "ALOHA"
    elif 'bridge' in name:
        return "BRIDGE"
    return "LIBERO"


def _apply_gripper_transform(actions, robot_platform):
    if robot_platform == "LIBERO":
        return apply_libero_gripper_transform(actions)
    elif robot_platform == "CALVIN":
        return apply_calvin_gripper_transform(actions)
    return actions


def load_all_episodes(data_dir: str, dataset_name: str, max_episodes: int = None,
                      robot_platform: str = None, split: str = "train"):
    """Load all episodes from RLDS dataset as continuous trajectories."""
    import tensorflow_datasets as tfds

    platform = _detect_robot_platform(dataset_name, robot_platform)
    print(f"\nLoading all episodes from {dataset_name} (split={split}, platform={platform})...")

    ds = tfds.load(dataset_name, data_dir=data_dir, split=split)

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

    print(f"Loaded {len(episodes)} episodes")
    return episodes


@torch.no_grad()
def test_continuous_episode(
    model: Ablation1Model,
    episode_actions: np.ndarray,
    action_horizon: int,
    device: torch.device
):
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
    z_e = model.encoder(actions_tensor)
    q_output = model.quantizer(z_e)
    reconstructed = model.decoder(q_output.z_q)

    # Flatten back to continuous
    reconstructed_flat = reconstructed.cpu().numpy().reshape(-1, action_dim)

    # Remove padding
    reconstructed_flat = reconstructed_flat[:num_steps]

    return reconstructed_flat


@torch.no_grad()
def evaluate_consecutive_trajectories(
    model: Ablation1Model,
    episodes: List[dict],
    action_horizon: int,
    device: torch.device
) -> Dict[str, float]:
    """
    Evaluate model on consecutive trajectories (same as test_ablation1_models.py).

    This evaluates complete episodes without shuffling, providing more realistic
    reconstruction quality metrics including regional analysis.
    """
    model.eval()

    all_mae = []
    all_mse = []
    regional_stats = {'begin': [], 'middle': [], 'end': []}
    per_dim_errors = []

    for ep in tqdm.tqdm(episodes, desc="Evaluating consecutive trajectories"):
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
def evaluate_shuffled_batches(
    model: Ablation1Model,
    episodes: List[dict],
    action_horizon: int,
    device: torch.device,
    num_batches: int = 100
):
    """
    Evaluate using shuffled batches for temporal consistency comparison.
    This computes MAE on shuffled trajectory chunks to compare with consecutive evaluation.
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
def compute_aggregated_utilization(
    model: Ablation1Model,
    episodes: List[dict],
    action_horizon: int,
    device: torch.device
) -> Dict[str, float]:
    """
    Compute codebook utilization metrics by aggregating across ALL episodes first.

    This is the correct way to compute entropy-based metrics (not averaging per-batch).
    Same implementation as test_ablation1_models.py.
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

            for level in range(min(L, num_levels)):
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

            for level in range(min(L, num_levels)):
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
        if np.sum(level_attention_sums[level]) > 0:
            dist = level_attention_sums[level]
        elif np.sum(level_top1_counts[level]) > 0:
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
# Main
# =============================================================================

ALL_METHODS = [
    # Discrete - Single Level
    'vqvae_gradient',
    'vqvae_ema',
    'simvq',
    'optvq',  # Original OptVQ: discrete, Sinkhorn for balanced assignment
    # Discrete - Multi Level (RVQ)
    'simrvq',
    'optrvq',  # OptVQ with residual structure (4 levels)
    'rvq_ema',
    'rvq_commitment',
    # Continuous
    'softvq',
    'softrvq',  # SoftVQ with residual structure (4 levels)
    'msrq_single',  # MSRQ single level (no residual)
    'msrq',
    'msrq_full',  # MSRQ with full Stage 1 loss (L1 + motion_loss + entropy)
]


def main():
    parser = argparse.ArgumentParser(description="Ablation 1: Quantization Method Comparison")

    # Method selection
    parser.add_argument('--method', type=str, default='msrq',
                       choices=ALL_METHODS + ['all'],
                       help='Quantization method to train/evaluate')

    # Data (same as Stage 1)
    parser.add_argument('--data_root_dir', type=str, default='/data/rlds',
                       help='Root directory containing RLDS datasets')
    parser.add_argument('--dataset_name', type=str, default='libero_spatial_no_noops',
                       help='Name of the dataset')
    parser.add_argument('--robot_platform', type=str, default=None,
                       choices=['LIBERO', 'CALVIN', 'ALOHA', 'BRIDGE'],
                       help='Robot platform (auto-detected from dataset_name if not set)')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum samples to cache (None = all)')
    parser.add_argument('--action_horizon', type=int, default=8,
                       help='Number of action timesteps per sample')

    # Model (same as Stage 1)
    parser.add_argument('--action_dim', type=int, default=7)
    parser.add_argument('--code_dim', type=int, default=32)
    parser.add_argument('--num_codes', type=int, default=256)
    parser.add_argument('--num_levels', type=int, default=4)
    parser.add_argument('--hidden_dim', type=int, default=512,
                       help='Encoder/Decoder hidden dim (Stage 1 uses 512)')
    parser.add_argument('--num_layers', type=int, default=4,
                       help='Encoder/Decoder transformer layers (Stage 1 uses 4)')

    # Training (same as Stage 1)
    parser.add_argument('--batch_size', type=int, default=512,
                       help='Batch size (same as Stage 1)')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate (Stage 1 uses 1e-3)')
    parser.add_argument('--max_steps', type=int, default=10000,
                       help='Max training steps (Stage 1 uses 10000)')
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--eval_interval', type=int, default=2500,
                       help='Eval interval (Stage 1 uses 2500)')
    parser.add_argument('--save_interval', type=int, default=2500,
                       help='Save interval (Stage 1 uses 2500)')
    parser.add_argument('--warmup_steps', type=int, default=1000,
                       help='Warmup steps for OneCycleLR scheduler')

    # Output
    parser.add_argument('--output_dir', type=str, default='outputs/ablation1_experiment')
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--checkpoint_path', type=str, default=None)

    # Consecutive trajectory evaluation (same as test_ablation1_models.py)
    parser.add_argument('--eval_data_dir', type=str, default=None,
                       help='Data dir for consecutive trajectory evaluation (e.g., datasets/modified_libero_rlds). If not set, uses shuffled batch evaluation.')
    parser.add_argument('--eval_dataset_name', type=str, default=None,
                       help='Dataset name for evaluation (default: same as --dataset_name)')
    parser.add_argument('--eval_split', type=str, default='train',
                       help='Dataset split for evaluation (default: train)')
    parser.add_argument('--max_eval_episodes', type=int, default=None,
                       help='Maximum episodes for consecutive trajectory evaluation (None = all)')

    # Temperature clamp (for MSRQ learnable temperature)
    parser.add_argument('--temperature_min', type=float, default=None,
                       help='Temperature lower bound (e.g. 0.07), None=unclamped')
    parser.add_argument('--temperature_max', type=float, default=None,
                       help='Temperature upper bound (e.g. 0.5), None=unclamped')

    # Device
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # =========================================================================
    # Set robot platform constants (must be done BEFORE importing leap)
    # =========================================================================
    platform = _detect_robot_platform(args.dataset_name, args.robot_platform)
    if platform != "LIBERO":
        import leap.vla.constants as vla_constants
        platform_map = {
            "LIBERO": vla_constants.LIBERO_CONSTANTS,
            "ALOHA": vla_constants.ALOHA_CONSTANTS,
            "BRIDGE": vla_constants.BRIDGE_CONSTANTS,
            "CALVIN": vla_constants.CALVIN_CONSTANTS,
        }
        constants = platform_map[platform]
        vla_constants.ROBOT_PLATFORM = platform
        vla_constants.NUM_ACTIONS_CHUNK = constants["NUM_ACTIONS_CHUNK"]
        vla_constants.ACTION_DIM = constants["ACTION_DIM"]
        vla_constants.PROPRIO_DIM = constants["PROPRIO_DIM"]
        vla_constants.ACTION_PROPRIO_NORMALIZATION_TYPE = constants["ACTION_PROPRIO_NORMALIZATION_TYPE"]
        print(f"\n[Constants] Set to {platform}: ACTION_DIM={vla_constants.ACTION_DIM}, "
              f"NUM_ACTIONS_CHUNK={vla_constants.NUM_ACTIONS_CHUNK}")

    # Resolve eval dataset name (default: same as training dataset)
    if args.eval_dataset_name is None:
        args.eval_dataset_name = args.dataset_name

    # =========================================================================
    # Setup distributed training (same as Stage 1)
    # =========================================================================
    is_distributed = "RANK" in os.environ
    if is_distributed:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
    else:
        rank = 0
        world_size = 1
        device = torch.device(args.device)

    is_main = (rank == 0)

    # Set seed (different per rank for data diversity)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    if is_main:
        print(f"Using device: {device}")
        if is_distributed:
            print(f"Distributed training: {world_size} GPUs")

    # Create output directory (only on main)
    output_dir = Path(args.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Sync output_dir across ranks
    if is_distributed:
        dist.barrier()

    # Cache actions from RLDS (same as Stage 1, with DDP sharding)
    cached_actions = cache_actions_from_rlds(
        data_root_dir=Path(args.data_root_dir),
        dataset_name=args.dataset_name,
        max_samples=args.max_samples,
        world_size=world_size,
        rank=rank,
    )

    # Create dataset (same as Stage 1)
    dataset = CachedActionsDataset(
        cached_actions=cached_actions,
        action_horizon=args.action_horizon,
    )

    # Simple collate function (same as Stage 1)
    def actions_collate_fn(batch):
        actions = torch.stack([b['actions'] for b in batch])
        return {'actions': actions}

    # For DDP: each rank already has its own shard of data, so we can shuffle locally
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,  # Local shuffle (data already sharded)
        num_workers=0,  # Same as Stage 1 (cached data, no need for workers)
        collate_fn=actions_collate_fn,
        pin_memory=True,
        drop_last=True,  # Same as Stage 1
    )

    # Determine methods to run
    if args.method == 'all':
        methods = ALL_METHODS
    else:
        methods = [args.method]

    # Pre-load episodes for consecutive trajectory evaluation (if requested)
    eval_episodes = None
    if args.eval_data_dir and is_main:
        print("\n" + "="*60)
        print("Loading episodes for consecutive trajectory evaluation")
        print("="*60)
        eval_episodes = load_all_episodes(
            args.eval_data_dir, args.eval_dataset_name, args.max_eval_episodes,
            robot_platform=platform, split=args.eval_split
        )

    # Results table
    results_table = []
    use_consecutive_eval = (args.eval_data_dir is not None)

    for method in methods:
        if is_main:
            print(f"\n{'='*60}")
            print(f"Training: {method}")
            print(f"{'='*60}\n")

        # Create quantizer
        quantizer_config = {
            'num_codes': args.num_codes,
            'code_dim': args.code_dim,
            'num_levels': args.num_levels,
            'temperature_min': args.temperature_min,
            'temperature_max': args.temperature_max,
        }
        quantizer = create_quantizer(method, quantizer_config)

        # Determine if we should use full Stage 1 loss
        # msrq_full uses L1 + motion_loss (exactly like Stage 1 training)
        use_full_stage1_loss = (method == 'msrq_full')

        # Create model (same architecture as Stage 1)
        model = Ablation1Model(
            quantizer=quantizer,
            action_dim=args.action_dim,
            code_dim=args.code_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            use_full_stage1_loss=use_full_stage1_loss,
            motion_loss_weight=0.1,  # Stage 1 default
            code_balancing_loss_weight=0.3,  # Stage 1 default
        ).to(device)

        if is_main and use_full_stage1_loss:
            print(f"  Using full Stage 1 loss: L1 + motion_loss(0.1) + code_balance_loss(0.3) + entropy_loss")

        # Wrap with DDP
        if is_distributed:
            model = DDP(model, device_ids=[rank], find_unused_parameters=True)

        method_dir = output_dir / method
        if is_main:
            method_dir.mkdir(exist_ok=True)

            # Save config
            config = {
                'method': method,
                'action_dim': args.action_dim,
                'action_horizon': args.action_horizon,
                'code_dim': args.code_dim,
                'hidden_dim': args.hidden_dim,
                'num_layers': args.num_layers,
                'num_codes': args.num_codes,
                'num_levels': args.num_levels,
                'batch_size': args.batch_size,
                'max_steps': args.max_steps,
                'learning_rate': args.lr,
                'use_full_stage1_loss': use_full_stage1_loss,
                'motion_loss_weight': 0.1,
                'code_balancing_loss_weight': 0.3,
            }
            with open(method_dir / 'config.json', 'w') as f:
                json.dump(config, f, indent=2)

        if is_distributed:
            dist.barrier()

        if args.eval_only:
            # Load checkpoint
            ckpt_path = args.checkpoint_path or (method_dir / 'best.pt')
            if Path(ckpt_path).exists():
                model_to_load = model.module if is_distributed else model
                model_to_load.load_state_dict(torch.load(ckpt_path, map_location=device))
                if is_main:
                    print(f"Loaded checkpoint: {ckpt_path}")
            else:
                if is_main:
                    print(f"Warning: Checkpoint not found at {ckpt_path}")
        else:
            # Train using step-based loop
            optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            warmup_steps = args.warmup_steps
            effective_total_steps = max(args.max_steps, 2)
            effective_pct_start = min(warmup_steps / effective_total_steps, 0.3)
            scheduler = OneCycleLR(
                optimizer,
                max_lr=args.lr,
                total_steps=effective_total_steps,
                pct_start=effective_pct_start,
                anneal_strategy='cos',
            )

            best_mae = train_loop(
                model=model,
                dataloader=dataloader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                max_steps=args.max_steps,
                eval_interval=args.eval_interval,
                save_interval=args.save_interval,
                method_dir=method_dir,
                is_main=is_main,
                is_distributed=is_distributed,
                use_full_stage1_loss=use_full_stage1_loss,
            )

        # Final evaluation (only on main)
        if is_main:
            print(f"\nFinal evaluation for {method}:")
            model_to_eval = model.module if is_distributed else model

            # Use consecutive trajectory evaluation if eval_data_dir is provided
            if use_consecutive_eval and eval_episodes is not None:
                print("  Using consecutive trajectory evaluation (same as test_ablation1_models.py)")

                # Evaluate on consecutive trajectories
                metrics = evaluate_consecutive_trajectories(
                    model_to_eval, eval_episodes, args.action_horizon, device
                )

                # Compute aggregated utilization metrics
                util_metrics = compute_aggregated_utilization(
                    model_to_eval, eval_episodes, args.action_horizon, device
                )
                metrics.update(util_metrics)

                # Evaluate with shuffled batches (for temporal consistency comparison)
                print(f"  Evaluating with shuffled batches (for delta-MAE calculation)...")
                shuffled_metrics = evaluate_shuffled_batches(
                    model_to_eval, eval_episodes, args.action_horizon, device
                )
                metrics['shuffled_mae'] = shuffled_metrics['shuffled_mae']

                # Format results (same as test_ablation1_models.py)
                result = {
                    'method': method,
                    'mae': metrics['mae'],
                    'rmse': metrics['rmse'],
                    'begin_mae': metrics['begin_mae'],
                    'middle_mae': metrics['middle_mae'],
                    'end_mae': metrics['end_mae'],
                    'shuffled_mae': metrics['shuffled_mae'],
                    'top1_utilization': metrics.get('top1_utilization', 0),
                    'top1_argmax_utilization': metrics.get('top1_argmax_utilization', 0),
                    'entropy_ratio': metrics.get('entropy_ratio', 0),
                    'effective_count': metrics.get('effective_count', 0),
                }

                print(f"  MAE↓: {metrics['mae']:.6f}")
                print(f"  Shuffled MAE: {metrics['shuffled_mae']:.6f}")
                print(f"  ∆-MAE (temporal consistency): {abs(metrics['shuffled_mae'] - metrics['mae']):.6f}")
                print(f"  RMSE: {metrics['rmse']:.6f}")
                print(f"  Regional - Begin: {metrics['begin_mae']:.4f}, Middle: {metrics['middle_mae']:.4f}, End: {metrics['end_mae']:.4f}")
                print(f"  Top-1†: {metrics.get('top1_argmax_utilization', 0):.1f}%")
                print(f"  Ent.‡: {metrics.get('entropy_ratio', 0):.1f}%")
                print(f"  Eff.: {metrics.get('effective_count', 0):.1f}")

            else:
                # Fallback to shuffled batch evaluation
                metrics = evaluate(model_to_eval, dataloader, device)

                # Format results
                result = {
                    'method': method,
                    'mae': metrics['mae'],
                    'delta_mae': metrics['delta_mae'],
                    'top1_utilization': metrics.get('top1_utilization', 0),
                    'entropy_ratio': metrics.get('entropy_ratio', 0),
                    'effective_count': metrics.get('effective_count', 0),
                }

                print(f"  MAE: {metrics['mae']:.4f}")
                print(f"  Delta-MAE: {metrics['delta_mae']:.4f}")
                print(f"  Top-1 Utilization: {metrics.get('top1_utilization', 0):.1f}%")
                print(f"  Entropy Ratio: {metrics.get('entropy_ratio', 0):.1f}%")
                print(f"  Effective Count: {metrics.get('effective_count', 0):.1f}")

            results_table.append(result)

            # Save metrics
            with open(method_dir / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)

        # Sync before next method
        if is_distributed:
            dist.barrier()

    # Print final results table (only on main)
    if is_main:
        print(f"\n{'='*80}")
        if use_consecutive_eval:
            print("ABLATION 1 RESULTS: Quantization Method Comparison (Consecutive Trajectory)")
        else:
            print("ABLATION 1 RESULTS: Quantization Method Comparison (Shuffled Batch)")
        print(f"{'='*80}")

        # Find best MAE for delta calculation
        best_mae = min(r['mae'] for r in results_table) if results_table else 0

        if use_consecutive_eval:
            # Consecutive trajectory evaluation format (same as test_ablation1_models.py)
            print(f"\n{'Method':<18} {'Top-1†':>8} {'Ent.‡':>8} {'Eff.':>8} {'MAE↓':>10} {'∆-MAE§':>10}")
            print("-" * 80)

            for r in sorted(results_table, key=lambda x: x['mae']):
                delta_mae_str = f"{r['delta_mae']:.6f}" if 'delta_mae' in r else "N/A"
                print(f"{r['method']:<18} {r.get('top1_argmax_utilization', 0):>7.1f}% "
                      f"{r.get('entropy_ratio', 0):>7.1f}% {r.get('effective_count', 0):>8.1f} "
                      f"{r['mae']:>10.6f} {delta_mae_str:>10}")

            print("-" * 80)
            print("† Top-1: unique codes selected by argmax")
            print("‡ Ent.: entropy ratio (H/log K × 100%)")
            print("Eff.: effective count = exp(H)")
            print("§ ∆-MAE: |shuffled_mae - mae|, temporal consistency (lower = better)")

            # Also print regional analysis
            print(f"\n{'Method':<18} {'Begin':>10} {'Middle':>10} {'End':>10}")
            print("-" * 50)
            for r in sorted(results_table, key=lambda x: x['mae']):
                print(f"{r['method']:<18} {r.get('begin_mae', 0):>10.6f} "
                      f"{r.get('middle_mae', 0):>10.6f} {r.get('end_mae', 0):>10.6f}")
            print("-" * 50)

        else:
            # Shuffled batch evaluation format (original)
            print(f"{'Method':<20} {'Top-1%':>8} {'Ent.%':>8} {'Eff.':>8} {'MAE':>10} {'Δ-MAE':>10}")
            print("-" * 80)

            for r in sorted(results_table, key=lambda x: x['mae']):
                print(f"{r['method']:<20} {r['top1_utilization']:>7.1f}% {r['entropy_ratio']:>7.1f}% "
                      f"{r['effective_count']:>8.1f} {r['mae']:>10.4f} {r.get('delta_mae', 0):>10.4f}")

            print("-" * 80)

        # Compute delta_mae for all results (temporal consistency metric)
        for r in results_table:
            if 'shuffled_mae' in r and 'mae' in r:
                r['delta_mae'] = abs(r['shuffled_mae'] - r['mae'])

        # Save results table
        with open(output_dir / 'results_table.json', 'w') as f:
            json.dump(results_table, f, indent=2)

        print(f"\nResults saved to: {output_dir / 'results_table.json'}")

    # Cleanup DDP
    if is_distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

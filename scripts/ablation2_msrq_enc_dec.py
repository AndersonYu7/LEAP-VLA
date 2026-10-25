"""
Ablation 2: Encoder/Decoder Architecture Comparison for MSRQ

Compares different encoder/decoder architectures:
- MLP: Simple feedforward, no temporal modeling
- CNN: 1D CNN, local temporal context
- Transformer: Causal (unidirectional) Transformer
- BiTransformer: Bidirectional Transformer (BiCT style)

Combined with 2 MSRQ loss settings:
- msrq: L1 + entropy_loss
- msrq_full: L1 + motion_loss(0.1) + code_balance_loss(0.3) + entropy_loss

Total: 4 architectures x 2 loss settings = 8 experiments

Usage:
    # Train single configuration
    python scripts/ablation2_msrq_enc_dec.py --encoder_type bitransformer --loss_type msrq_full

    # Train all 8 experiments
    python scripts/ablation2_msrq_enc_dec.py --run_all

    # Resume training
    python scripts/ablation2_msrq_enc_dec.py --resume outputs/ablation2_experiment_xxx
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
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
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from leap.models.quantizers.msrq import MSRQ


# =============================================================================
# Encoder Architectures
# =============================================================================

class MLPEncoder(nn.Module):
    """
    MLP Encoder: No temporal modeling, treats sequence as flat vector.

    Architecture:
        actions (B, T, D) -> flatten -> MLP -> reshape -> z_e (B, T, code_dim)
    """

    def __init__(
        self,
        action_dim: int = 7,
        action_horizon: int = 8,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.code_dim = code_dim

        input_dim = action_dim * action_horizon  # 7 * 8 = 56
        output_dim = code_dim * action_horizon   # 32 * 8 = 256

        # Build MLP layers
        layers = []
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:  # No activation after last layer
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

        self.mlp = nn.Sequential(*layers)

        # Learnable scale
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: (B, T, action_dim)
        Returns:
            z_e: (B, T, code_dim)
        """
        B, T, D = actions.shape

        # Flatten
        x = actions.reshape(B, -1)  # (B, T * D)

        # MLP
        x = self.mlp(x)  # (B, T * code_dim)

        # Reshape
        z_e = x.reshape(B, T, self.code_dim)  # (B, T, code_dim)

        return z_e * self.scale


class MLPDecoder(nn.Module):
    """
    MLP Decoder: No temporal modeling, treats sequence as flat vector.
    """

    def __init__(
        self,
        action_dim: int = 7,
        action_horizon: int = 8,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.code_dim = code_dim

        input_dim = code_dim * action_horizon    # 32 * 8 = 256
        output_dim = action_dim * action_horizon  # 7 * 8 = 56

        # Build MLP layers
        layers = []
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

        self.mlp = nn.Sequential(*layers)

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_q: (B, T, code_dim)
        Returns:
            actions_pred: (B, T, action_dim)
        """
        B, T, _ = z_q.shape

        # Flatten
        x = z_q.reshape(B, -1)  # (B, T * code_dim)

        # MLP
        x = self.mlp(x)  # (B, T * action_dim)

        # Reshape
        actions_pred = x.reshape(B, T, self.action_dim)  # (B, T, action_dim)

        return actions_pred


class CNNEncoder(nn.Module):
    """
    CNN Encoder: Local temporal context only (no global attention).

    Architecture:
        actions (B, T, D) -> Conv1d stack -> z_e (B, T, code_dim)
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim

        # Build CNN layers
        layers = []
        in_channels = action_dim

        for i in range(num_layers):
            out_channels = hidden_dim if i < num_layers - 1 else code_dim
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
                nn.GroupNorm(min(8, out_channels), out_channels),
                nn.GELU(),
            ])
            if i < num_layers - 1:
                layers.append(nn.Dropout(dropout))
            in_channels = out_channels

        self.cnn = nn.Sequential(*layers)

        # Learnable scale
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: (B, T, action_dim)
        Returns:
            z_e: (B, T, code_dim)
        """
        # (B, T, D) -> (B, D, T)
        x = actions.transpose(1, 2)

        # CNN
        x = self.cnn(x)  # (B, code_dim, T)

        # (B, code_dim, T) -> (B, T, code_dim)
        z_e = x.transpose(1, 2)

        return z_e * self.scale


class CNNDecoder(nn.Module):
    """
    CNN Decoder: Local temporal context only.
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim

        # Build CNN layers
        layers = []
        in_channels = code_dim

        for i in range(num_layers):
            out_channels = hidden_dim if i < num_layers - 1 else action_dim
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, padding_mode="replicate"),
            ])
            if i < num_layers - 1:
                layers.extend([
                    nn.GroupNorm(min(8, out_channels), out_channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ])
            in_channels = out_channels

        self.cnn = nn.Sequential(*layers)

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_q: (B, T, code_dim)
        Returns:
            actions_pred: (B, T, action_dim)
        """
        # (B, T, code_dim) -> (B, code_dim, T)
        x = z_q.transpose(1, 2)

        # CNN
        x = self.cnn(x)  # (B, action_dim, T)

        # (B, action_dim, T) -> (B, T, action_dim)
        actions_pred = x.transpose(1, 2)

        return actions_pred


class TransformerEncoder(nn.Module):
    """
    Causal Transformer Encoder: Unidirectional attention (can only attend to past).

    Architecture:
        actions (B, T, D) -> CNN (local) -> pos_embed -> CausalTransformer -> proj -> z_e
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        **kwargs,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        # Local encoder: 1D CNN
        self.local_encoder = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )

        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Causal Transformer (using decoder layer for causal masking)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, code_dim)

        # Learnable scale
        self.scale = nn.Parameter(torch.ones(1))

        # Cache for causal mask
        self._causal_mask = None

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal mask for transformer."""
        if self._causal_mask is None or self._causal_mask.size(0) < seq_len:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
            self._causal_mask = mask
        return self._causal_mask[:seq_len, :seq_len]

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: (B, T, action_dim)
        Returns:
            z_e: (B, T, code_dim)
        """
        B, T, _ = actions.shape

        # Local encoding
        x = actions.transpose(1, 2)  # (B, D, T)
        x = self.local_encoder(x)    # (B, hidden, T)
        x = x.transpose(1, 2)        # (B, T, hidden)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Causal mask
        causal_mask = self._get_causal_mask(T, x.device)

        # Causal Transformer (self-attention with causal mask)
        # Using decoder with memory=x for self-attention
        x = self.transformer(x, x, tgt_mask=causal_mask)

        # Project to code_dim
        z_e = self.output_proj(x)

        return z_e * self.scale


class TransformerDecoder(nn.Module):
    """
    Causal Transformer Decoder: Unidirectional attention.
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        **kwargs,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(code_dim, hidden_dim)

        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Causal Transformer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # Local decoder: 1D CNN
        self.local_decoder = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, action_dim, kernel_size=3, padding=1, padding_mode="replicate"),
        )

        # Cache for causal mask
        self._causal_mask = None

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Generate causal mask for transformer."""
        if self._causal_mask is None or self._causal_mask.size(0) < seq_len:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
            self._causal_mask = mask
        return self._causal_mask[:seq_len, :seq_len]

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_q: (B, T, code_dim)
        Returns:
            actions_pred: (B, T, action_dim)
        """
        B, T, _ = z_q.shape

        # Project to hidden
        x = self.input_proj(z_q)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Causal mask
        causal_mask = self._get_causal_mask(T, x.device)

        # Causal Transformer
        x = self.transformer(x, x, tgt_mask=causal_mask)

        # Local decoder
        x = x.transpose(1, 2)        # (B, hidden, T)
        x = self.local_decoder(x)    # (B, action_dim, T)
        actions_pred = x.transpose(1, 2)  # (B, T, action_dim)

        return actions_pred


class BiTransformerEncoder(nn.Module):
    """
    Bidirectional Transformer Encoder (BiCT style).

    Architecture:
        actions (B, T, D) -> CNN (local) -> pos_embed -> BiTransformer -> proj -> z_e
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        **kwargs,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        # Local encoder: 1D CNN
        self.local_encoder = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )

        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Bidirectional Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, code_dim)

        # Learnable scale
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: (B, T, action_dim)
        Returns:
            z_e: (B, T, code_dim)
        """
        B, T, _ = actions.shape

        # Local encoding
        x = actions.transpose(1, 2)  # (B, D, T)
        x = self.local_encoder(x)    # (B, hidden, T)
        x = x.transpose(1, 2)        # (B, T, hidden)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Bidirectional Transformer (no mask = full attention)
        x = self.transformer(x)

        # Project to code_dim
        z_e = self.output_proj(x)

        return z_e * self.scale


class BiTransformerDecoder(nn.Module):
    """
    Bidirectional Transformer Decoder (BiCT style).
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        **kwargs,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(code_dim, hidden_dim)

        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Bidirectional Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Local decoder: 1D CNN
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
        x = self.input_proj(z_q)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Bidirectional Transformer
        x = self.transformer(x)

        # Local decoder
        x = x.transpose(1, 2)        # (B, hidden, T)
        x = self.local_decoder(x)    # (B, action_dim, T)
        actions_pred = x.transpose(1, 2)  # (B, T, action_dim)

        return actions_pred


# =============================================================================
# Encoder/Decoder Factory
# =============================================================================

ENCODER_TYPES = {
    'mlp': MLPEncoder,
    'cnn': CNNEncoder,
    'transformer': TransformerEncoder,
    'bitransformer': BiTransformerEncoder,
}

DECODER_TYPES = {
    'mlp': MLPDecoder,
    'cnn': CNNDecoder,
    'transformer': TransformerDecoder,
    'bitransformer': BiTransformerDecoder,
}


def create_encoder(encoder_type: str, **kwargs) -> nn.Module:
    """Create encoder by type."""
    if encoder_type not in ENCODER_TYPES:
        raise ValueError(f"Unknown encoder type: {encoder_type}. Available: {list(ENCODER_TYPES.keys())}")

    # Filter kwargs based on encoder type
    if encoder_type == 'mlp':
        # MLP only needs: action_dim, action_horizon, code_dim, hidden_dim, num_layers, dropout
        filtered = {k: v for k, v in kwargs.items()
                    if k in ['action_dim', 'action_horizon', 'code_dim', 'hidden_dim', 'num_layers', 'dropout']}
    elif encoder_type == 'cnn':
        # CNN only needs: action_dim, code_dim, hidden_dim, num_layers, dropout
        filtered = {k: v for k, v in kwargs.items()
                    if k in ['action_dim', 'code_dim', 'hidden_dim', 'num_layers', 'dropout']}
    else:
        # Transformer types need all kwargs
        filtered = kwargs

    return ENCODER_TYPES[encoder_type](**filtered)


def create_decoder(decoder_type: str, **kwargs) -> nn.Module:
    """Create decoder by type."""
    if decoder_type not in DECODER_TYPES:
        raise ValueError(f"Unknown decoder type: {decoder_type}. Available: {list(DECODER_TYPES.keys())}")

    # Filter kwargs based on decoder type
    if decoder_type == 'mlp':
        filtered = {k: v for k, v in kwargs.items()
                    if k in ['action_dim', 'action_horizon', 'code_dim', 'hidden_dim', 'num_layers', 'dropout']}
    elif decoder_type == 'cnn':
        filtered = {k: v for k, v in kwargs.items()
                    if k in ['action_dim', 'code_dim', 'hidden_dim', 'num_layers', 'dropout']}
    else:
        filtered = kwargs

    return DECODER_TYPES[decoder_type](**filtered)


# =============================================================================
# Loss Functions (same as ablation1)
# =============================================================================

def motion_consistency_loss(pred_actions: torch.Tensor, gt_actions: torch.Tensor) -> torch.Tensor:
    """
    Motion Consistency Loss: Match velocity and acceleration, not just position.
    (Same as ablation1)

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


def code_balance_loss(soft_probs: torch.Tensor, level_weights: list = None) -> torch.Tensor:
    """
    Code Balancing Loss: Encourage uniform codebook usage across ALL RVQ levels.
    (Same as ablation1)

    IMPORTANT: This version uses soft_probs (from softmax) which HAS GRADIENTS!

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
    # Handle different input shapes
    if soft_probs.dim() == 3:
        # (B, T, K) - single level, add level dimension
        soft_probs = soft_probs.unsqueeze(2)  # (B, T, 1, K)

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
# Model Wrapper
# =============================================================================

class Ablation2Model(nn.Module):
    """
    Ablation 2 Model: Encoder + MSRQ Quantizer + Decoder
    """

    def __init__(
        self,
        encoder_type: str,
        action_dim: int = 7,
        action_horizon: int = 8,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_codes: int = 256,
        num_levels: int = 4,
        temperature: float = 0.1,
        temperature_min: float = None,
        temperature_max: float = None,
        use_full_loss: bool = False,
        motion_loss_weight: float = 0.1,
        code_balance_weight: float = 0.3,
    ):
        super().__init__()

        self.encoder_type = encoder_type
        self.use_full_loss = use_full_loss
        self.motion_loss_weight = motion_loss_weight
        self.code_balance_weight = code_balance_weight

        # Create encoder
        encoder_kwargs = dict(
            action_dim=action_dim,
            action_horizon=action_horizon,
            code_dim=code_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.encoder = create_encoder(encoder_type, **encoder_kwargs)

        # Create MSRQ quantizer (same settings for both msrq and msrq_full)
        # The difference is only in the LOSS computation, not the quantizer itself
        self.quantizer = MSRQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            temperature=temperature,
            learnable_temperature=True,
            learnable_scales=True,       # Default in MSRQ
            entropy_reg_weight=1.0,      # Default in MSRQ
            temperature_min=temperature_min,
            temperature_max=temperature_max,
        )

        # Create decoder
        self.decoder = create_decoder(encoder_type, **encoder_kwargs)

    def forward(self, actions: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            actions: (B, T, action_dim)

        Returns:
            Dict with z_e, z_q, actions_pred, quantizer_output
        """
        # Encode
        z_e = self.encoder(actions)  # (B, T, code_dim)

        # Quantize (MSRQ expects 3D input: B, T, D)
        q_output = self.quantizer(z_e)
        z_q = q_output.z_q  # (B, T, code_dim)

        # Decode
        actions_pred = self.decoder(z_q)  # (B, T, action_dim)

        return {
            'z_e': z_e,
            'z_q': z_q,
            'actions_pred': actions_pred,
            'quantizer_output': q_output,
        }

    def compute_loss(self, output: Dict, actions: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Compute loss (same as ablation1).

        Args:
            output: Forward pass output
            actions: Ground truth actions

        Returns:
            total_loss, loss_dict
        """
        # Reconstruction loss (L1) - same as Stage 1
        recon_loss = F.l1_loss(output['actions_pred'], actions)

        # Motion loss (only for full loss mode)
        motion_loss = torch.tensor(0.0, device=actions.device)
        if self.use_full_loss:
            motion_loss = motion_consistency_loss(output['actions_pred'], actions)

        # Code balance loss (only for full loss mode)
        cb_loss = torch.tensor(0.0, device=actions.device)
        if self.use_full_loss:
            q_output = output['quantizer_output']
            if q_output.attention_weights is not None:
                cb_loss = code_balance_loss(q_output.attention_weights)

        # Quantizer-specific losses
        q_output = output['quantizer_output']
        commitment_loss = q_output.commitment_loss
        codebook_loss = q_output.codebook_loss

        # Get quantizer's internal loss (entropy loss for MSRQ)
        aux_loss_tensor = torch.tensor(0.0, device=actions.device)
        aux_loss_value = 0.0
        if q_output.aux_info and 'total_loss' in q_output.aux_info:
            aux_loss = q_output.aux_info['total_loss']
            if isinstance(aux_loss, torch.Tensor):
                aux_loss_tensor = aux_loss
                aux_loss_value = aux_loss.item()
            else:
                aux_loss_value = float(aux_loss)
                aux_loss_tensor = torch.tensor(aux_loss_value, device=actions.device)

        # Total loss = recon + quantizer losses (same as ablation1)
        total_loss = recon_loss

        # Add motion loss (only for full loss mode)
        if self.use_full_loss:
            total_loss = total_loss + self.motion_loss_weight * motion_loss

        # Add code balance loss (only for full loss mode)
        if self.use_full_loss:
            total_loss = total_loss + self.code_balance_weight * cb_loss

        # Add commitment loss if applicable
        if isinstance(commitment_loss, torch.Tensor):
            total_loss = total_loss + commitment_loss
        elif commitment_loss > 0:
            total_loss = total_loss + commitment_loss

        # Add codebook loss if applicable
        if isinstance(codebook_loss, torch.Tensor):
            total_loss = total_loss + codebook_loss
        elif codebook_loss > 0:
            total_loss = total_loss + codebook_loss

        # Add aux loss (entropy regularization for MSRQ)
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
# Dataset - Same as ablation1 / Stage 1
# =============================================================================

class CachedActionsDataset(torch.utils.data.Dataset):
    """
    Lightweight dataset for Stage 1 VQ-VAE training.
    (Same as ablation1 for consistency)

    Stage 1 only needs GT actions (no images, no text), so we pre-cache all
    actions in memory for maximum training speed.
    """

    def __init__(self, actions: list, action_horizon: int = 8):
        self.actions = actions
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

        return actions


def cache_actions_from_rlds(
    data_root_dir: Path,
    dataset_name: str,
    max_samples: int = None,
    world_size: int = 1,
    rank: int = 0,
) -> list:
    """
    Cache actions from RLDS dataset (same as ablation1 / Stage 1).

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
    pbar = tqdm(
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
# Evaluation Functions (same as ablation1)
# =============================================================================

@torch.no_grad()
def evaluate(
    model: 'Ablation2Model',
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model and compute metrics (same as ablation1)."""
    model.eval()

    total_mae = 0.0
    total_mse = 0.0
    total_samples = 0

    # For delta-MAE (smoothness)
    all_actions_pred = []
    all_actions_gt = []

    for batch in dataloader:
        actions = batch.to(device)
        B = actions.shape[0]

        output = model(actions)
        actions_pred = output['actions_pred']

        # MAE and MSE
        mae = F.l1_loss(actions_pred, actions, reduction='sum').item()
        mse = F.mse_loss(actions_pred, actions, reduction='sum').item()

        total_mae += mae
        total_mse += mse
        total_samples += B * actions.shape[1] * actions.shape[2]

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

    result = {
        'mae': avg_mae,
        'mse': avg_mse,
        'rmse': math.sqrt(avg_mse),
        'delta_mae': delta_mae,
    }

    model.train()
    return result


def apply_libero_gripper_transform(actions):
    """Apply LIBERO gripper transform to match training data (same as ablation1)."""
    actions = actions.copy()
    gripper = actions[..., -1]
    gripper = 1 - np.clip(gripper, 0, 1)
    actions[..., -1] = gripper
    return actions


def load_all_episodes(data_dir: str, dataset_name: str, max_episodes: int = None):
    """Load all episodes from RLDS dataset as continuous trajectories (same as ablation1)."""
    import tensorflow_datasets as tfds

    print(f"\nLoading all episodes from {dataset_name}...")

    ds = tfds.load(dataset_name, data_dir=data_dir, split="train")

    is_libero = 'libero' in dataset_name.lower()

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

        if is_libero:
            episode_actions = apply_libero_gripper_transform(episode_actions)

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
    model: 'Ablation2Model',
    episode_actions: np.ndarray,
    action_horizon: int,
    device: torch.device
):
    """Test VQ-VAE reconstruction on a continuous episode (same as ablation1)."""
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

    # Call quantizer with training=False explicitly if supported
    import inspect
    if hasattr(model.quantizer, 'forward'):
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
def evaluate_consecutive_trajectories(
    model: 'Ablation2Model',
    episodes: List[dict],
    action_horizon: int,
    device: torch.device
) -> Dict[str, float]:
    """Evaluate model on consecutive trajectories (same as ablation1)."""
    model.eval()

    all_mae = []
    all_mse = []
    regional_stats = {'begin': [], 'middle': [], 'end': []}
    per_dim_errors = []

    for ep in tqdm(episodes, desc="Evaluating consecutive trajectories"):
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


# =============================================================================
# Training
# =============================================================================

def train_model(
    model: Ablation2Model,
    dataloader: DataLoader,
    output_dir: Path,
    max_steps: int = 50000,
    learning_rate: float = 1e-4,
    warmup_steps: int = 1000,
    save_freq: int = 5000,
    eval_freq: int = 1000,
    log_freq: int = 100,
    device: str = "cuda",
    is_main: bool = True,
    is_distributed: bool = False,
):
    """Train model with periodic evaluation (same as ablation1)."""
    model.train()

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # Scheduler (handle edge case where max_steps is very small)
    effective_total_steps = max(max_steps, 2)  # At least 2 to avoid division by zero
    effective_pct_start = min(warmup_steps / effective_total_steps, 0.3)  # Clamp to reasonable value
    scheduler = OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        total_steps=effective_total_steps,
        pct_start=effective_pct_start,
        anneal_strategy='cos',
    )

    # Training state
    step = 0
    best_mae = float('inf')
    metrics_history = []
    model_unwrapped = model.module if is_distributed else model

    # Progress bar
    pbar = tqdm(total=max_steps, disable=not is_main, desc="Training")

    while step < max_steps:
        for batch in dataloader:
            if step >= max_steps:
                break

            actions = batch.to(device)

            # Forward
            output = model(actions)

            # Loss (compute_loss is not wrapped by DDP, use unwrapped model)
            loss, loss_dict = model_unwrapped.compute_loss(output, actions)

            # Backward
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()

            step += 1

            # Logging
            if step % log_freq == 0 and is_main:
                pbar.set_postfix({
                    'loss': f"{loss_dict['total']:.4f}",
                    'recon': f"{loss_dict['recon']:.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.2e}",
                })
                metrics_history.append({'step': step, **loss_dict})

            pbar.update(1)

            # Evaluate periodically (same as ablation1)
            if step % eval_freq == 0 and is_main:
                model_to_eval = model.module if is_distributed else model
                eval_metrics = evaluate(model_to_eval, dataloader, device)
                print(f"\n  Eval @ step {step}: MAE={eval_metrics['mae']:.6f}, RMSE={eval_metrics['rmse']:.6f}, delta_MAE={eval_metrics['delta_mae']:.6f}")

                if eval_metrics['mae'] < best_mae:
                    best_mae = eval_metrics['mae']
                    save_checkpoint(model, optimizer, scheduler, step, best_mae, output_dir / "best.pt")
                    print(f"  New best MAE: {best_mae:.6f}")

                model.train()

            # Save checkpoint
            if step % save_freq == 0 and is_main:
                save_checkpoint(model, optimizer, scheduler, step, best_mae, output_dir / f"checkpoint-{step}.pt")

    pbar.close()

    # Final save
    if is_main:
        save_checkpoint(model, optimizer, scheduler, step, best_mae, output_dir / "final.pt")

        # Save metrics
        with open(output_dir / "metrics.json", 'w') as f:
            json.dump(metrics_history, f, indent=2)

    return best_mae


def save_checkpoint(model, optimizer, scheduler, step, best_loss, path):
    """Save checkpoint."""
    # Get model state dict (handle DDP)
    model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()

    torch.save({
        'model': model_state,
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'step': step,
        'best_loss': best_loss,
    }, path)
    print(f"Saved checkpoint to {path}")


# =============================================================================
# Main
# =============================================================================

ENCODER_TYPES_LIST = ['mlp', 'cnn', 'transformer', 'bitransformer']
LOSS_TYPES_LIST = ['msrq', 'msrq_full']


def main():
    parser = argparse.ArgumentParser(description="Ablation 2: Encoder/Decoder Architecture Comparison")

    # Experiment selection
    parser.add_argument('--encoder_type', type=str, default='bitransformer',
                        choices=ENCODER_TYPES_LIST,
                        help='Encoder/Decoder architecture type')
    parser.add_argument('--loss_type', type=str, default='msrq_full',
                        choices=LOSS_TYPES_LIST,
                        help='Loss type: msrq or msrq_full')
    parser.add_argument('--run_all', action='store_true',
                        help='Run all 8 experiments')

    # Data
    parser.add_argument('--data_dir', type=str, default='/data/rlds',
                        help='RLDS data directory')
    parser.add_argument('--dataset_name', type=str, default='libero_spatial_no_noops',
                        help='Dataset name')
    parser.add_argument('--max_episodes', type=int, default=-1,
                        help='Max episodes to load (-1 for all)')

    # Architecture
    parser.add_argument('--action_dim', type=int, default=7)
    parser.add_argument('--action_horizon', type=int, default=8)
    parser.add_argument('--code_dim', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)

    # MSRQ
    parser.add_argument('--num_codes', type=int, default=256)
    parser.add_argument('--num_levels', type=int, default=4)
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--temperature_min', type=float, default=None,
                        help='Temperature lower bound (e.g. 0.07), None=unclamped')
    parser.add_argument('--temperature_max', type=float, default=None,
                        help='Temperature upper bound (e.g. 0.5), None=unclamped')

    # Training (same as ablation1 / Stage 1)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--max_steps', type=int, default=10000)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--warmup_steps', type=int, default=1000)
    parser.add_argument('--save_freq', type=int, default=10000)
    parser.add_argument('--eval_freq', type=int, default=1000,
                        help='Evaluation frequency (same as ablation1)')
    parser.add_argument('--log_freq', type=int, default=100)

    # Output
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (auto-generated if not specified)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from experiment directory')

    # Distributed (--local_rank kept for backward compat, but env var is preferred)
    parser.add_argument('--local_rank', type=int, default=-1)

    args = parser.parse_args()

    # Setup distributed (use env var like torchrun sets, same as ablation1)
    is_distributed = "RANK" in os.environ
    if is_distributed:
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        is_main = local_rank == 0
        world_size = dist.get_world_size()
        args.local_rank = local_rank
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        is_main = True
        world_size = 1

    # Create output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = f"outputs/ablation2_experiment_{timestamp}"

    output_dir = Path(args.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Determine experiments to run
    if args.run_all:
        experiments = [(enc, loss) for enc in ENCODER_TYPES_LIST for loss in LOSS_TYPES_LIST]
    else:
        experiments = [(args.encoder_type, args.loss_type)]

    if is_main:
        print(f"\n{'='*60}")
        print("Ablation 2: Encoder/Decoder Architecture Comparison")
        print(f"{'='*60}")
        print(f"Output directory: {output_dir}")
        print(f"Experiments to run: {len(experiments)}")
        for enc, loss in experiments:
            print(f"  - {enc} + {loss}")
        print(f"{'='*60}\n")

    # Load dataset once using RLDS infrastructure (same as ablation1)
    # Cache actions to memory for fast training
    cached_actions = cache_actions_from_rlds(
        data_root_dir=Path(args.data_dir),
        dataset_name=args.dataset_name,
        max_samples=args.max_episodes if args.max_episodes > 0 else None,
        world_size=world_size,
        rank=args.local_rank if is_distributed else 0,
    )

    dataset = CachedActionsDataset(
        actions=cached_actions,
        action_horizon=args.action_horizon,
    )

    # RLDS already shards data per-GPU during load_cached_actions(),
    # so no DistributedSampler needed (would cause double sharding).
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    # Run experiments
    results = {}
    for encoder_type, loss_type in experiments:
        exp_name = f"{encoder_type}_{loss_type}"
        exp_dir = output_dir / exp_name

        if is_main:
            exp_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n{'='*60}")
            print(f"Running experiment: {exp_name}")
            print(f"{'='*60}")

        # Create model
        model = Ablation2Model(
            encoder_type=encoder_type,
            action_dim=args.action_dim,
            action_horizon=args.action_horizon,
            code_dim=args.code_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            num_codes=args.num_codes,
            num_levels=args.num_levels,
            temperature=args.temperature,
            temperature_min=args.temperature_min,
            temperature_max=args.temperature_max,
            use_full_loss=(loss_type == 'msrq_full'),
            motion_loss_weight=0.1,
            code_balance_weight=0.3,
        ).to(device)

        if is_distributed:
            model = DDP(model, device_ids=[args.local_rank])

        if is_main:
            # Count parameters
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Total parameters: {total_params / 1e6:.2f}M")
            print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")

        # Train (with periodic evaluation, same as ablation1)
        best_mae = train_model(
            model=model,
            dataloader=dataloader,
            output_dir=exp_dir,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            save_freq=args.save_freq,
            eval_freq=args.eval_freq,
            log_freq=args.log_freq,
            device=device,
            is_main=is_main,
            is_distributed=is_distributed,
        )

        results[exp_name] = best_mae

        if is_main:
            # Save config
            config = {
                'encoder_type': encoder_type,
                'loss_type': loss_type,
                'action_dim': args.action_dim,
                'action_horizon': args.action_horizon,
                'code_dim': args.code_dim,
                'hidden_dim': args.hidden_dim,
                'num_layers': args.num_layers,
                'num_heads': args.num_heads,
                'num_codes': args.num_codes,
                'num_levels': args.num_levels,
                'temperature': args.temperature,
                'batch_size': args.batch_size,
                'max_steps': args.max_steps,
                'learning_rate': args.learning_rate,
                'best_loss': best_mae,
            }
            with open(exp_dir / "config.json", 'w') as f:
                json.dump(config, f, indent=2)

    # Print summary
    if is_main:
        print(f"\n{'='*60}")
        print("Ablation 2 Summary (Best MAE)")
        print(f"{'='*60}")
        for exp_name, mae in sorted(results.items(), key=lambda x: x[1]):
            print(f"  {exp_name}: MAE={mae:.6f}")
        print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()

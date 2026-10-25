"""
MSRQ: Multi-level Soft Residual Quantization (Ours)
===================================================

Implementation of MSRQ from the LEAP-VLA paper.
This is our novel contribution for continuous action representation.

Key innovations:
- Soft attention over prototypes (fully differentiable)
- Multi-level residual structure (coarse-to-fine)
- Learnable per-level temperature
- No codebook collapse (soft attention uses all prototypes)

Formula:
    Level 1: z_1 = soft_attend(z_e, prototypes_1)
    Level 2: z_2 = soft_attend(residual_1, prototypes_2)  where residual_1 = z_e - z_1
    ...
    Final:   z = z_1 + z_2 + ... + z_L

Where:
    attention = softmax(-||x - prototypes||² / τ)
    soft_attend(x, prototypes) = Σ(attention * prototypes)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .base import BaseQuantizer, QuantizerOutput


class MSRQ(BaseQuantizer):
    """
    Multi-level Soft Residual Quantization.

    Our novel quantization method that combines:
    - Soft attention (continuous, differentiable)
    - Residual structure (coarse-to-fine decomposition)
    - Learnable temperature (adaptive hardness)

    This is the quantization method used in LEAP-VLA (Stage 1).
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 4,
        commitment_weight: float = 0.0,  # Not used (fully differentiable)
        temperature: float = 0.1,
        learnable_temperature: bool = True,
        learnable_scales: bool = True,
        entropy_reg_weight: float = 1.0,  # Match original Stage 1 (vq_loss weight = 1.0)
        temperature_min: float = None,    # Temperature lower bound (None=unclamped)
        temperature_max: float = None,    # Temperature upper bound (None=unclamped)
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )

        self.initial_temperature = temperature
        self.learnable_temperature = learnable_temperature
        self.learnable_scales = learnable_scales
        self.entropy_reg_weight = entropy_reg_weight
        self.temperature_min = temperature_min
        self.temperature_max = temperature_max

        # Learnable prototypes for each level
        # Initialize with scaled random (Xavier-like)
        self.prototypes = nn.ParameterList([
            nn.Parameter(torch.randn(num_codes, code_dim) * (code_dim ** -0.5))
            for _ in range(num_levels)
        ])

        # Per-level learnable temperature
        # Higher τ → softer (more uniform), Lower τ → harder (more peaked)
        if learnable_temperature:
            # Initialize log_temperature so exp(log_temp) = initial_temperature
            self.log_temperatures = nn.ParameterList([
                nn.Parameter(torch.tensor([float(math.log(temperature))]))
                for _ in range(num_levels)
            ])
        else:
            self.register_buffer('fixed_temperature', torch.tensor([temperature]))

        # Optional: learnable scaling for each level
        if learnable_scales:
            self.level_scales = nn.ParameterList([
                nn.Parameter(torch.ones(1))
                for _ in range(num_levels)
            ])
        else:
            self.level_scales = None

    def get_temperature(self, level: int) -> torch.Tensor:
        """Get temperature for a level (learnable or fixed)."""
        if self.learnable_temperature:
            tau = torch.exp(self.log_temperatures[level])
            if self.temperature_min is not None or self.temperature_max is not None:
                tau = torch.clamp(tau, min=self.temperature_min, max=self.temperature_max)
            return tau
        else:
            return self.fixed_temperature

    def _soft_attend(
        self,
        x: torch.Tensor,
        level: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Soft attention over prototypes at a single level.

        Args:
            x: (B, T, D) input tensor
            level: which level's prototypes to use

        Returns:
            z_q: (B, T, D) soft-quantized output (weighted sum of prototypes)
            attention: (B, T, K) attention weights over prototypes
        """
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)  # (N, D) where N = B*T

        prototypes = self.prototypes[level]  # (K, D)
        tau = self.get_temperature(level)

        # Compute squared L2 distances: ||x - p||² = ||x||² + ||p||² - 2*x@p.T
        dist2 = (
            torch.sum(x_flat ** 2, dim=1, keepdim=True) +  # (N, 1)
            torch.sum(prototypes ** 2, dim=1) -             # (K,)
            2 * torch.einsum('nd,kd->nk', x_flat, prototypes)  # (N, K)
        )

        # Soft attention: closer prototypes get higher weight
        attention = F.softmax(-dist2 / tau, dim=-1)  # (N, K)

        # Weighted sum of prototypes
        z_q = torch.einsum('nk,kd->nd', attention, prototypes)  # (N, D)

        # Reshape back
        z_q = z_q.reshape(B, T, D)
        attention = attention.reshape(B, T, -1)

        return z_q, attention

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Forward pass through MSRQ.

        Args:
            z_e: (B, T, code_dim) encoder output
            return_indices: Whether to return top-1 indices

        Returns:
            QuantizerOutput with z_q and attention weights
        """
        B, T, D = z_e.shape
        device = z_e.device

        residual = z_e.clone()
        z_q_sum = torch.zeros_like(z_e)
        all_attentions = []
        entropy_loss = torch.tensor(0.0, device=device)

        for level in range(self.num_levels):
            # Soft attention over prototypes
            z_q_level, attention = self._soft_attend(residual, level)

            # Apply learnable scale if enabled
            if self.level_scales is not None:
                z_q_level = z_q_level * self.level_scales[level]

            # Accumulate
            z_q_sum = z_q_sum + z_q_level
            all_attentions.append(attention)

            # Update residual for next level
            residual = residual - z_q_level

            # Entropy regularization: encourage uniform usage (only during training)
            # Higher entropy = more diverse prototype usage
            if self.training:
                avg_attention = attention.mean(dim=[0, 1])  # (K,)
                entropy = -torch.sum(avg_attention * torch.log(avg_attention + 1e-8))
                max_entropy = math.log(self.num_codes)
                # Normalize and invert: 0 = max entropy (good), 1 = min entropy (bad)
                entropy_loss = entropy_loss + (1 - entropy / max_entropy)

        # Stack attentions: (B, T, L, K)
        attention_weights = torch.stack(all_attentions, dim=2)

        # Get top-1 indices for metrics
        indices = None
        if return_indices:
            indices = attention_weights.argmax(dim=-1)  # (B, T, L)

        # Average entropy loss across levels
        entropy_loss = entropy_loss / self.num_levels

        return QuantizerOutput(
            z_q=z_q_sum,
            z_e=z_e,
            indices=indices,
            commitment_loss=0.0,  # No commitment loss (differentiable)
            codebook_loss=0.0,    # No codebook loss
            attention_weights=attention_weights,
            aux_info={
                'total_loss': self.entropy_reg_weight * entropy_loss,
                'entropy_loss': entropy_loss,
                'temperatures': [self.get_temperature(l).item() for l in range(self.num_levels)],
                'scales': [self.level_scales[l].item() for l in range(self.num_levels)] if self.level_scales else None,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        """Get prototypes for a specific level."""
        return self.prototypes[level]

    def compute_metrics(self, output: QuantizerOutput) -> dict:
        """
        Compute utilization metrics for MSRQ.

        For soft methods, we use top-1 assignment for utilization metrics.
        """
        metrics = super().compute_metrics(output)

        # Add MSRQ-specific metrics
        if output.aux_info:
            metrics['entropy_loss'] = output.aux_info.get('entropy_loss', 0.0)
            temps = output.aux_info.get('temperatures', [])
            for i, t in enumerate(temps):
                metrics[f'level{i}_temperature'] = t

        return metrics

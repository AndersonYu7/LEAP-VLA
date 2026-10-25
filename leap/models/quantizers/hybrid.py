"""
Hybrid Quantizer: Discrete + Continuous Blending
=================================================

Implementation of hybrid approach that blends discrete (z_q) and
continuous (z_e) representations with a learnable mixing parameter α.

Formula (matches Stage1_Evolution_Report.md v5.2):
    z_out = (1 - α) × z_q + α × z_e

Where:
    - z_q: Discretely quantized representation (from SimRVQ, hard argmin)
    - z_e: Continuous encoder output
    - α: Learnable mixing coefficient (initialized at 0.0 = pure discrete)

    α = 0: pure discrete (100% z_q)
    α = 1: pure continuous (100% z_e)

Key finding from original experiment:
    After training, α typically converges to ~0.93, indicating that
    the model learns to prefer continuous (92.9%) over discrete (7.1%).
    This insight led to the design of MSRQ (fully soft/continuous).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .base import BaseQuantizer, QuantizerOutput
from .sim_vq import SimRVQ


class HybridQuantizer(BaseQuantizer):
    """
    Hybrid Quantizer with learnable discrete/continuous blending.

    Uses SimRVQ (discrete, hard argmin) as the quantizer backbone and blends
    with the continuous encoder output.

    This matches the original v5.2 experiment in Stage1_Evolution_Report.md:
    - z_q: discrete from SimVQ/SimRVQ (hard assignment)
    - z_e: continuous encoder output
    - z_hybrid = (1-α) × z_q + α × z_e

    Key findings from original experiment:
    - α learned to ~0.93 (92.9% continuous, 7.1% discrete)
    - Model strongly prefers continuous → led to MSRQ design
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 4,
        commitment_weight: float = 0.25,
        initial_alpha: float = 0.0,  # Start with pure discrete (α=0 means 100% z_q)
        learnable_alpha: bool = True,
        alpha_constraint: str = 'sigmoid',  # 'sigmoid', 'clamp', 'none'
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )

        self.alpha_constraint = alpha_constraint
        self.learnable_alpha = learnable_alpha

        # SimRVQ as the discrete quantizer (hard argmin, not soft!)
        self.quantizer = SimRVQ(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            beta=commitment_weight,
        )

        # Learnable mixing coefficient
        if learnable_alpha:
            if alpha_constraint == 'sigmoid':
                # Use logit so sigmoid(logit) = initial_alpha
                # Clamp to avoid log(0) when initial_alpha is 0 or 1
                clamped_alpha = max(min(initial_alpha, 1 - 1e-6), 1e-6)
                initial_logit = math.log(clamped_alpha / (1 - clamped_alpha))
                self.alpha_logit = nn.Parameter(torch.tensor([initial_logit]))
            else:
                self.alpha_raw = nn.Parameter(torch.tensor([initial_alpha]))
        else:
            self.register_buffer('fixed_alpha', torch.tensor([initial_alpha]))

    @property
    def alpha(self) -> torch.Tensor:
        """Get the current alpha value with constraints."""
        if not self.learnable_alpha:
            return self.fixed_alpha

        if self.alpha_constraint == 'sigmoid':
            return torch.sigmoid(self.alpha_logit)
        elif self.alpha_constraint == 'clamp':
            return torch.clamp(self.alpha_raw, 0.0, 1.0)
        else:
            return self.alpha_raw

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Hybrid quantization: blend discrete and continuous.

        Formula (matches Stage1_Evolution_Report.md v5.2):
            z_hybrid = (1 - α) × z_q + α × z_e

            α = 0: pure discrete (100% z_q)
            α = 1: pure continuous (100% z_e)

        Args:
            z_e: (B, T, D) encoder output
            return_indices: Whether to return top-1 indices

        Returns:
            QuantizerOutput with blended z_q
        """
        # Get discrete quantization from SimRVQ
        discrete_output = self.quantizer(z_e, return_indices=return_indices)

        # Blend discrete and continuous
        # α → 0: more discrete, α → 1: more continuous
        alpha = self.alpha
        z_q = (1 - alpha) * discrete_output.z_q + alpha * z_e

        # Get VQ losses from discrete quantizer
        vq_loss = discrete_output.aux_info.get('total_loss', 0.0) if discrete_output.aux_info else 0.0

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=discrete_output.indices,
            commitment_loss=discrete_output.commitment_loss,
            codebook_loss=discrete_output.codebook_loss,
            attention_weights=None,  # SimRVQ doesn't have attention weights
            aux_info={
                'total_loss': vq_loss,
                'alpha': alpha.item(),
                'discrete_ratio': (1 - alpha).item(),  # How much discrete
                'continuous_ratio': alpha.item(),       # How much continuous
                'discrete_z_q': discrete_output.z_q,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        return self.quantizer.get_codebook(level)

    def compute_metrics(self, output: QuantizerOutput) -> dict:
        """Compute metrics including alpha value."""
        metrics = super().compute_metrics(output)

        if output.aux_info:
            metrics['alpha'] = output.aux_info.get('alpha', 0.0)

        return metrics


class HybridVQVAE(BaseQuantizer):
    """
    Alternative hybrid using VQ-VAE as discrete backbone.

    For comparison with MSRQ-based hybrid.
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        commitment_weight: float = 0.25,
        use_ema: bool = True,
        initial_alpha: float = 1.0,
        learnable_alpha: bool = True,
    ):
        from .vq_vae import VQVAEGradient, VQVAEEMA

        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            commitment_weight=commitment_weight,
        )

        # VQ-VAE as discrete quantizer
        if use_ema:
            self.quantizer = VQVAEEMA(
                num_codes=num_codes,
                code_dim=code_dim,
                commitment_weight=commitment_weight,
            )
        else:
            self.quantizer = VQVAEGradient(
                num_codes=num_codes,
                code_dim=code_dim,
                commitment_weight=commitment_weight,
            )

        # Learnable mixing coefficient
        if learnable_alpha:
            initial_logit = math.log(initial_alpha / (1 - initial_alpha + 1e-6))
            self.alpha_logit = nn.Parameter(torch.tensor([initial_logit]))
        else:
            self.register_buffer('alpha_logit', torch.tensor([0.0]))  # alpha=0.5

        self.learnable_alpha = learnable_alpha

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit)

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        discrete_output = self.quantizer(z_e, return_indices=return_indices)

        alpha = self.alpha
        z_q = alpha * discrete_output.z_q + (1 - alpha) * z_e

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=discrete_output.indices,
            commitment_loss=discrete_output.commitment_loss,
            codebook_loss=discrete_output.codebook_loss,
            aux_info={
                'total_loss': discrete_output.aux_info.get('total_loss', 0.0) if discrete_output.aux_info else 0.0,
                'alpha': alpha.item(),
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        return self.quantizer.get_codebook(level)

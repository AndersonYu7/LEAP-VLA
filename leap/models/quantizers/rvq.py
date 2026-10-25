"""
Residual Vector Quantization (RVQ)
==================================

Implementation of RVQ from SoundStream (TASLP'21) and related works.

Reference implementations:
- https://github.com/lucidrains/vector-quantize-pytorch
- https://github.com/wesbz/SoundStream

Two variants:
1. RVQEMA: Uses EMA for codebook updates (SoundStream style)
2. RVQCommitment: Uses gradient with commitment loss (VQ-VAE style)

Key concept: Residual quantization where each level quantizes the
residual error from previous levels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

from .base import BaseQuantizer, QuantizerOutput


class ResidualVQLayer(nn.Module):
    """Single RVQ layer with optional EMA or gradient updates."""

    def __init__(
        self,
        num_codes: int,
        code_dim: int,
        use_ema: bool = True,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        commitment_weight: float = 0.25,
        init_scale: float = 1.0,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.use_ema = use_ema
        self.decay = decay
        self.epsilon = epsilon
        self.commitment_weight = commitment_weight

        if use_ema:
            # Use kaiming_uniform initialization (lucidrains standard)
            codebook = torch.empty(num_codes, code_dim)
            nn.init.kaiming_uniform_(codebook)
            self.register_buffer('codebook', codebook)
            self.register_buffer('ema_cluster_size', torch.zeros(num_codes))
            self.register_buffer('ema_w', self.codebook.clone())
        else:
            # Gradient-based: use uniform like VQ-VAE (standard approach)
            codebook = torch.empty(num_codes, code_dim)
            codebook.uniform_(-init_scale / num_codes, init_scale / num_codes)
            self.codebook = nn.Parameter(codebook)

    def forward(self, z_e: torch.Tensor):
        """
        Args:
            z_e: (N, D) input to quantize
        Returns:
            z_q: (N, D) quantized output
            indices: (N,) codebook indices
            commitment_loss: scalar
            codebook_loss: scalar
        """
        N, D = z_e.shape

        codebook = self.codebook

        # Compute distances
        distances = (
            torch.sum(z_e ** 2, dim=1, keepdim=True)
            + torch.sum(codebook ** 2, dim=1)
            - 2 * torch.matmul(z_e, codebook.t())
        )

        indices = torch.argmin(distances, dim=1)
        z_q = F.embedding(indices, codebook)

        # Compute losses
        commitment_loss = F.mse_loss(z_e, z_q.detach())

        if self.use_ema:
            codebook_loss = torch.tensor(0.0, device=z_e.device)
            # EMA updates during training
            if self.training:
                encodings = F.one_hot(indices, self.num_codes).float()
                cluster_size = encodings.sum(0)
                self.ema_cluster_size.data.mul_(self.decay).add_(
                    cluster_size, alpha=1 - self.decay
                )

                dw = torch.matmul(encodings.t(), z_e)
                self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)

                n = self.ema_cluster_size.sum()
                cluster_size_normalized = (
                    (self.ema_cluster_size + self.epsilon)
                    / (n + self.num_codes * self.epsilon) * n
                )
                self.codebook.data.copy_(self.ema_w / cluster_size_normalized.unsqueeze(1))
        else:
            codebook_loss = F.mse_loss(z_q, z_e.detach())

        return z_q, indices, commitment_loss, codebook_loss


class RVQEMA(BaseQuantizer):
    """
    Residual Vector Quantization with EMA updates.

    Each level quantizes the residual from previous levels.
    Codebook is updated using exponential moving average.

    Reference: https://github.com/lucidrains/vector-quantize-pytorch
    Paper: SoundStream (TASLP'21) - https://arxiv.org/abs/2107.03312
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 4,
        commitment_weight: float = 0.25,
        decay: float = 0.99,
        share_codebook: bool = False,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )

        self.decay = decay
        self.share_codebook = share_codebook

        if share_codebook:
            # All levels share the same codebook
            self.layers = nn.ModuleList([
                ResidualVQLayer(num_codes, code_dim, use_ema=True, decay=decay)
            ])
        else:
            # Each level has its own codebook
            self.layers = nn.ModuleList([
                ResidualVQLayer(num_codes, code_dim, use_ema=True, decay=decay)
                for _ in range(num_levels)
            ])

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Residual quantization: each level quantizes the residual.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with z_q and per-level indices
        """
        B, T, D = z_e.shape
        z_e_flat = z_e.reshape(-1, D)

        residual = z_e_flat.clone()
        z_q_sum = torch.zeros_like(z_e_flat)
        all_indices = []
        total_commitment_loss = 0.0

        for level in range(self.num_levels):
            layer_idx = 0 if self.share_codebook else level
            z_q_level, indices, commit_loss, _ = self.layers[layer_idx](residual)

            z_q_sum = z_q_sum + z_q_level
            residual = residual - z_q_level.detach()  # Detach for residual
            all_indices.append(indices)
            total_commitment_loss += commit_loss

        z_q = z_q_sum.reshape(B, T, D)
        indices = torch.stack(all_indices, dim=-1).reshape(B, T, self.num_levels)

        # Straight-through estimator
        z_q = z_e + (z_q - z_e).detach()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=(total_commitment_loss / self.num_levels).item(),
            codebook_loss=0.0,
            aux_info={
                'total_loss': self.commitment_weight * total_commitment_loss / self.num_levels,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        layer_idx = 0 if self.share_codebook else level
        return self.layers[layer_idx].codebook


class RVQCommitment(BaseQuantizer):
    """
    Residual Vector Quantization with gradient-based updates.

    Uses commitment loss and codebook loss like original VQ-VAE.

    Reference: https://github.com/lucidrains/vector-quantize-pytorch
    Paper: VQ-VAE (NeurIPS'17) applied to residual structure
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 4,
        commitment_weight: float = 0.25,
        share_codebook: bool = False,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )

        self.share_codebook = share_codebook

        if share_codebook:
            self.layers = nn.ModuleList([
                ResidualVQLayer(num_codes, code_dim, use_ema=False,
                               commitment_weight=commitment_weight)
            ])
        else:
            self.layers = nn.ModuleList([
                ResidualVQLayer(num_codes, code_dim, use_ema=False,
                               commitment_weight=commitment_weight)
                for _ in range(num_levels)
            ])

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Residual quantization with gradient-based codebook learning.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with z_q and per-level indices
        """
        B, T, D = z_e.shape
        z_e_flat = z_e.reshape(-1, D)

        residual = z_e_flat.clone()
        z_q_sum = torch.zeros_like(z_e_flat)
        all_indices = []
        total_commitment_loss = 0.0
        total_codebook_loss = 0.0

        for level in range(self.num_levels):
            layer_idx = 0 if self.share_codebook else level
            z_q_level, indices, commit_loss, codebook_loss = self.layers[layer_idx](residual)

            z_q_sum = z_q_sum + z_q_level
            residual = residual - z_q_level.detach()
            all_indices.append(indices)
            total_commitment_loss += commit_loss
            total_codebook_loss += codebook_loss

        z_q = z_q_sum.reshape(B, T, D)
        indices = torch.stack(all_indices, dim=-1).reshape(B, T, self.num_levels)

        # Straight-through estimator
        z_q = z_e + (z_q - z_e).detach()

        avg_commit = total_commitment_loss / self.num_levels
        avg_codebook = total_codebook_loss / self.num_levels

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=avg_commit.item(),
            codebook_loss=avg_codebook.item(),
            aux_info={
                'total_loss': avg_codebook + self.commitment_weight * avg_commit,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        layer_idx = 0 if self.share_codebook else level
        return self.layers[layer_idx].codebook

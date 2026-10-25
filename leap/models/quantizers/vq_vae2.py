"""
VQ-VAE-2 Hierarchical Quantizer (NeurIPS'19)
============================================

Implementation of VQ-VAE-2 hierarchical quantization from:
"Generating Diverse High-Fidelity Images with VQ-VAE-2" (Razavi et al., 2019)

Reference implementation:
- https://github.com/rosinality/vq-vae-2-pytorch

Key differences from VQ-VAE:
- Multiple hierarchical levels (top/bottom)
- Top level captures global structure
- Bottom level captures local details
- Conditioning from top to bottom
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

from .base import BaseQuantizer, QuantizerOutput


class VectorQuantizerEMA(nn.Module):
    """Single-level VQ with EMA updates (used internally by VQ-VAE-2)."""

    def __init__(
        self,
        num_codes: int,
        code_dim: int,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.decay = decay
        self.epsilon = epsilon

        self.register_buffer('codebook', torch.randn(num_codes, code_dim))
        self.register_buffer('ema_cluster_size', torch.zeros(num_codes))
        self.register_buffer('ema_w', self.codebook.clone())
        self._initialized = False

    def _init_from_data(self, z_e: torch.Tensor):
        if self._initialized:
            return
        if z_e.shape[0] >= self.num_codes:
            indices = torch.randperm(z_e.shape[0])[:self.num_codes]
            self.codebook.data.copy_(z_e[indices])
            self.ema_w.data.copy_(self.codebook.data)
        self._initialized = True

    def forward(self, z_e: torch.Tensor):
        """
        Args:
            z_e: (N, D) flattened encoder output
        Returns:
            z_q: (N, D) quantized output
            indices: (N,) codebook indices
        """
        self._init_from_data(z_e)

        # Compute distances
        distances = (
            torch.sum(z_e ** 2, dim=1, keepdim=True)
            + torch.sum(self.codebook ** 2, dim=1)
            - 2 * torch.matmul(z_e, self.codebook.t())
        )

        indices = torch.argmin(distances, dim=1)
        z_q = F.embedding(indices, self.codebook)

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
            cluster_size = (
                (self.ema_cluster_size + self.epsilon)
                / (n + self.num_codes * self.epsilon) * n
            )
            self.codebook.data.copy_(self.ema_w / cluster_size.unsqueeze(1))

        return z_q, indices


class VQVAE2(BaseQuantizer):
    """
    VQ-VAE-2: Hierarchical Vector Quantization.

    Uses 2 levels:
    - Top level: captures global/coarse structure
    - Bottom level: captures local/fine details with top conditioning

    Reference: https://github.com/rosinality/vq-vae-2-pytorch
    Paper: https://arxiv.org/abs/1906.00446 (NeurIPS'19)
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 2,
        commitment_weight: float = 0.25,
        decay: float = 0.99,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )

        self.decay = decay

        # Create quantizers for each level
        self.quantizers = nn.ModuleList([
            VectorQuantizerEMA(num_codes, code_dim, decay)
            for _ in range(num_levels)
        ])

        # Projection layers between levels
        # Top level: z_e -> z_q_top
        # Bottom level: concat(z_e, upsample(z_q_top)) -> z_q_bottom
        self.level_projs = nn.ModuleList([
            nn.Linear(code_dim, code_dim) for _ in range(num_levels)
        ])

        # Conditioning from top to bottom
        if num_levels > 1:
            self.cond_projs = nn.ModuleList([
                nn.Linear(code_dim, code_dim) for _ in range(num_levels - 1)
            ])

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Hierarchical quantization: top level first, then bottom with conditioning.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with hierarchical z_q and indices
        """
        B, T, D = z_e.shape
        device = z_e.device

        # Split timesteps across levels (top: coarse, bottom: fine)
        # For action sequences, we use temporal hierarchy
        all_z_q = []
        all_indices = []
        total_commitment_loss = 0.0

        # Process top level first
        z_e_top = self.level_projs[0](z_e)  # (B, T, D)
        z_e_flat = z_e_top.reshape(-1, D)
        z_q_top_flat, indices_top = self.quantizers[0](z_e_flat)
        z_q_top = z_q_top_flat.reshape(B, T, D)
        all_z_q.append(z_q_top)
        all_indices.append(indices_top.reshape(B, T))

        # Commitment loss for top level
        total_commitment_loss += F.mse_loss(z_e_top, z_q_top.detach())

        # Process remaining levels with conditioning from previous
        prev_z_q = z_q_top
        for level in range(1, self.num_levels):
            # Condition on previous level
            cond = self.cond_projs[level - 1](prev_z_q.detach())
            z_e_level = self.level_projs[level](z_e) + cond  # (B, T, D)

            z_e_flat = z_e_level.reshape(-1, D)
            z_q_flat, indices = self.quantizers[level](z_e_flat)
            z_q_level = z_q_flat.reshape(B, T, D)

            all_z_q.append(z_q_level)
            all_indices.append(indices.reshape(B, T))

            # Commitment loss
            total_commitment_loss += F.mse_loss(z_e_level, z_q_level.detach())

            prev_z_q = z_q_level

        # Combine all levels
        z_q = sum(all_z_q)  # Sum hierarchical representations
        indices = torch.stack(all_indices, dim=-1)  # (B, T, L)

        # Straight-through estimator
        z_q = z_e + (z_q - z_e).detach()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=(total_commitment_loss / self.num_levels).item(),
            codebook_loss=0.0,  # EMA update
            aux_info={
                'total_loss': self.commitment_weight * total_commitment_loss / self.num_levels,
                'per_level_z_q': all_z_q,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        return self.quantizers[level].codebook

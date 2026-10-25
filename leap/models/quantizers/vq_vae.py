"""
VQ-VAE Quantizers (NeurIPS'17)
==============================

Implementation of VQ-VAE quantization methods from:
"Neural Discrete Representation Learning" (van den Oord et al., 2017)

Reference implementations:
- https://github.com/ritheshkumar95/pytorch-vqvae
- https://github.com/MishaLaskin/vqvae

Two variants:
1. VQVAEGradient: Uses straight-through estimator (STE) with commitment loss
2. VQVAEEMA: Uses exponential moving average (EMA) for codebook updates
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .base import BaseQuantizer, QuantizerOutput


class VQVAEGradient(BaseQuantizer):
    """
    VQ-VAE with Gradient-based codebook updates (STE).

    Uses straight-through estimator for gradient flow and
    commitment loss for encoder regularization.

    Reference: https://github.com/ritheshkumar95/pytorch-vqvae
    Paper: https://arxiv.org/abs/1711.00937 (NeurIPS'17)
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        commitment_weight: float = 0.25,
        init_scale: float = 1.0,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            commitment_weight=commitment_weight,
        )

        # Learnable codebook embeddings
        self.codebook = nn.Embedding(num_codes, code_dim)
        # Initialize with uniform distribution (following original paper)
        self.codebook.weight.data.uniform_(-init_scale / num_codes, init_scale / num_codes)

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Quantize encoder output using nearest neighbor lookup.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with z_q, indices, and losses
        """
        B, T, D = z_e.shape

        # Flatten for distance computation
        z_e_flat = z_e.reshape(-1, D)  # (B*T, D)

        # Compute distances to all codebook entries
        # ||z_e - e||^2 = ||z_e||^2 + ||e||^2 - 2*z_e.e
        codebook_weights = self.codebook.weight  # (K, D)

        distances = (
            torch.sum(z_e_flat ** 2, dim=1, keepdim=True)  # (B*T, 1)
            + torch.sum(codebook_weights ** 2, dim=1)  # (K,)
            - 2 * torch.matmul(z_e_flat, codebook_weights.t())  # (B*T, K)
        )

        # Find nearest codebook entry
        indices = torch.argmin(distances, dim=1)  # (B*T,)

        # Get quantized vectors
        z_q_flat = self.codebook(indices)  # (B*T, D)
        z_q = z_q_flat.reshape(B, T, D)
        indices = indices.reshape(B, T)

        # Compute losses
        # Codebook loss: ||sg[z_e] - e||^2 (moves codebook towards encoder output)
        codebook_loss = F.mse_loss(z_q, z_e.detach())

        # Commitment loss: ||z_e - sg[e]||^2 (regularizes encoder)
        commitment_loss = F.mse_loss(z_e, z_q.detach())

        # Straight-through estimator: copy gradients from z_q to z_e
        z_q = z_e + (z_q - z_e).detach()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=commitment_loss.item(),
            codebook_loss=codebook_loss.item(),
            aux_info={
                'total_loss': codebook_loss + self.commitment_weight * commitment_loss,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        return self.codebook.weight


class VQVAEEMA(BaseQuantizer):
    """
    VQ-VAE with Exponential Moving Average (EMA) codebook updates.

    Codebook is updated using EMA of encoder outputs, which is more
    stable than gradient-based updates.

    Reference: https://github.com/ritheshkumar95/pytorch-vqvae
    Paper: https://arxiv.org/abs/1711.00937 (NeurIPS'17)
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        commitment_weight: float = 0.25,
        decay: float = 0.99,
        epsilon: float = 1e-5,
        init_scale: float = 1.0,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            commitment_weight=commitment_weight,
        )

        self.decay = decay
        self.epsilon = epsilon

        # Codebook embeddings (not learnable - updated via EMA)
        # Use uniform initialization like VQVAEGradient (standard approach)
        self.register_buffer('codebook', torch.empty(num_codes, code_dim))
        self.codebook.data.uniform_(-init_scale / num_codes, init_scale / num_codes)

        # EMA tracking buffers
        self.register_buffer('ema_cluster_size', torch.zeros(num_codes))
        self.register_buffer('ema_w', self.codebook.clone())

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Quantize encoder output using nearest neighbor lookup with EMA updates.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with z_q, indices, and losses
        """
        B, T, D = z_e.shape

        # Flatten for distance computation
        z_e_flat = z_e.reshape(-1, D)  # (B*T, D)

        # Compute distances to all codebook entries
        distances = (
            torch.sum(z_e_flat ** 2, dim=1, keepdim=True)
            + torch.sum(self.codebook ** 2, dim=1)
            - 2 * torch.matmul(z_e_flat, self.codebook.t())
        )

        # Find nearest codebook entry
        indices = torch.argmin(distances, dim=1)  # (B*T,)

        # Get quantized vectors
        z_q_flat = F.embedding(indices, self.codebook)  # (B*T, D)
        z_q = z_q_flat.reshape(B, T, D)

        # EMA updates (only during training)
        if self.training:
            # One-hot encoding of indices
            encodings = F.one_hot(indices, self.num_codes).float()  # (B*T, K)

            # Update cluster size
            cluster_size = encodings.sum(0)  # (K,)
            self.ema_cluster_size.data.mul_(self.decay).add_(
                cluster_size, alpha=1 - self.decay
            )

            # Update codebook embeddings
            dw = torch.matmul(encodings.t(), z_e_flat)  # (K, D)
            self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)

            # Normalize by cluster size
            n = self.ema_cluster_size.sum()
            cluster_size = (
                (self.ema_cluster_size + self.epsilon)
                / (n + self.num_codes * self.epsilon) * n
            )
            self.codebook.data.copy_(self.ema_w / cluster_size.unsqueeze(1))

        indices = indices.reshape(B, T)

        # Commitment loss only (codebook is updated via EMA)
        commitment_loss = F.mse_loss(z_e, z_q.detach())

        # Straight-through estimator
        z_q = z_e + (z_q - z_e).detach()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=commitment_loss.item(),
            codebook_loss=0.0,  # No codebook loss for EMA
            aux_info={
                'total_loss': self.commitment_weight * commitment_loss,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        return self.codebook

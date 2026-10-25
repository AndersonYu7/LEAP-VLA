"""
SimVQ: Simple Vector Quantization (ICCV'25)
============================================

Implementation of SimVQ from:
"SimVQ: Addressing Representation Collapse in Vector Quantized Models
with One Linear Layer" (Shen et al., ICCV 2025)

Reference implementation:
- https://github.com/youngsheen/SimVQ

Key idea: Freeze the codebook embedding and use a learnable linear
projection to transform THE CODEBOOK before distance computation.
This prevents codebook collapse by allowing gradients to flow to all codes.

IMPORTANT: The projection is applied to the CODEBOOK, NOT the input!
- Original (correct): quant_codebook = embedding_proj(codebook)
- Wrong: z_proj = projection(z_e)

Variants:
1. SimVQ: Single-level SimVQ
2. SimRVQ: SimVQ applied to residual structure (4 levels)
3. SimVQOptVQ: SimVQ with OptVQ-style optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseQuantizer, QuantizerOutput


class SimVQ(BaseQuantizer):
    """
    SimVQ: Vector Quantization with frozen codebook and learnable projection.

    IMPORTANT: The projection is applied to the CODEBOOK, not the input!
    This is the key insight that allows gradients to flow to all codebook entries.

    Reference: https://github.com/youngsheen/SimVQ/blob/main/taming/modules/vqvae/quantize.py
    Paper: https://arxiv.org/abs/2411.02038 (ICCV'25)

    Loss formulation (legacy=False, default):
        loss = beta * ||z_q.detach() - z||² + ||z_q - z.detach()||²
               ^commitment (→encoder)        ^codebook (→embedding_proj)
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        beta: float = 0.25,  # Renamed from commitment_weight to match original
        legacy: bool = False,  # Original default: legacy=False
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            commitment_weight=beta,
        )

        self.beta = beta
        self.legacy = legacy

        # Frozen codebook (embedding) - initialized with normal distribution
        # Original: nn.init.normal_(self.embedding.weight, mean=0, std=self.e_dim**-0.5)
        # Original: for p in self.embedding.parameters(): p.requires_grad = False
        codebook = torch.empty(num_codes, code_dim)
        nn.init.normal_(codebook, mean=0, std=code_dim ** -0.5)
        self.register_buffer('codebook', codebook)

        # Learnable projection: maps CODEBOOK to quantization space
        # This is the KEY insight of SimVQ - project codebook, NOT input!
        self.embedding_proj = nn.Linear(code_dim, code_dim)

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Quantize using frozen codebook with learnable projection on CODEBOOK.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with z_q and indices
        """
        B, T, D = z_e.shape
        z_flat = z_e.reshape(-1, D)  # (B*T, D)

        # Project the CODEBOOK (not the input!)
        # This allows gradients to flow to ALL codebook entries
        quant_codebook = self.embedding_proj(self.codebook)  # (K, D)

        # Compute L2 distances: (z - c)^2 = z^2 + c^2 - 2*z*c
        # Original: torch.einsum('bd,dn->bn', z_flattened, rearrange(quant_codebook, 'n d -> d n'))
        distances = (
            torch.sum(z_flat ** 2, dim=1, keepdim=True)  # (B*T, 1)
            + torch.sum(quant_codebook ** 2, dim=1)  # (K,)
            - 2 * torch.matmul(z_flat, quant_codebook.t())  # (B*T, K)
        )

        # Find nearest codebook entry (argmin for distance)
        indices = torch.argmin(distances, dim=1)  # (B*T,)

        # Get quantized vectors from PROJECTED codebook
        z_q_flat = F.embedding(indices, quant_codebook)  # (B*T, D)
        z_q = z_q_flat.reshape(B, T, D)
        indices = indices.reshape(B, T)

        # Loss computation - EXACTLY matching original SimVQ
        # Original has TWO terms: commitment (z→z_q) and codebook (z_q→z)
        if not self.legacy:
            # legacy=False (default): beta * commitment + codebook
            commitment_loss = self.beta * torch.mean((z_q.detach() - z_e) ** 2)
            codebook_loss = torch.mean((z_q - z_e.detach()) ** 2)
        else:
            # legacy=True: commitment + beta * codebook
            commitment_loss = torch.mean((z_q.detach() - z_e) ** 2)
            codebook_loss = self.beta * torch.mean((z_q - z_e.detach()) ** 2)

        total_vq_loss = commitment_loss + codebook_loss

        # Straight-through estimator: gradient flows through z_q
        z_q = z_e + (z_q - z_e).detach()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=commitment_loss.item() if isinstance(commitment_loss, torch.Tensor) else commitment_loss,
            codebook_loss=codebook_loss.item() if isinstance(codebook_loss, torch.Tensor) else codebook_loss,
            aux_info={
                'total_loss': total_vq_loss,
                'beta': self.beta,
                'legacy': self.legacy,
            }
        )

    def get_codebook(self, _level: int = 0) -> torch.Tensor:
        """Return the projected codebook. Level ignored for single-level quantizer."""
        return self.embedding_proj(self.codebook)


class SimRVQ(BaseQuantizer):
    """
    SimRVQ: SimVQ applied to Residual Vector Quantization structure.

    Each level has its own frozen codebook and learnable projection.
    IMPORTANT: Projection is applied to CODEBOOK, not input!
    Residual structure: each level quantizes the residual from previous levels.

    Reference: Combination of SimVQ and RVQ concepts
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 4,
        beta: float = 0.25,
        legacy: bool = False,
        share_codebook: bool = False,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=beta,
        )

        self.beta = beta
        self.legacy = legacy
        self.share_codebook = share_codebook

        # Initialize frozen codebooks with SimVQ-style initialization
        n_codebooks = 1 if share_codebook else num_levels
        for i in range(n_codebooks):
            cb = torch.empty(num_codes, code_dim)
            nn.init.normal_(cb, mean=0, std=code_dim ** -0.5)
            self.register_buffer(f'codebook_{i}', cb)

        # Learnable projections for each level - applied to CODEBOOK
        self.embedding_projs = nn.ModuleList([
            nn.Linear(code_dim, code_dim)
            for _ in range(num_levels)
        ])

    def _get_codebook(self, level: int) -> torch.Tensor:
        idx = 0 if self.share_codebook else level
        return getattr(self, f'codebook_{idx}')

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Residual quantization with SimVQ at each level.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with z_q and per-level indices
        """
        B, T, D = z_e.shape
        z_flat = z_e.reshape(-1, D)

        residual = z_flat.clone()
        z_q_sum = torch.zeros_like(z_flat)
        all_indices = []
        total_commitment_loss = 0.0
        total_codebook_loss = 0.0

        for level in range(self.num_levels):
            codebook = self._get_codebook(level)
            proj = self.embedding_projs[level]

            # Project the CODEBOOK (not the residual!)
            quant_codebook = proj(codebook)  # (K, D)

            # Compute L2 distances
            distances = (
                torch.sum(residual ** 2, dim=1, keepdim=True)
                + torch.sum(quant_codebook ** 2, dim=1)
                - 2 * torch.matmul(residual, quant_codebook.t())
            )

            # Find nearest codebook entry
            indices = torch.argmin(distances, dim=1)

            # Get quantized vectors from projected codebook
            z_q_level = F.embedding(indices, quant_codebook)

            # Loss computation matching SimVQ
            if not self.legacy:
                total_commitment_loss += self.beta * torch.mean((z_q_level.detach() - residual) ** 2)
                total_codebook_loss += torch.mean((z_q_level - residual.detach()) ** 2)
            else:
                total_commitment_loss += torch.mean((z_q_level.detach() - residual) ** 2)
                total_codebook_loss += self.beta * torch.mean((z_q_level - residual.detach()) ** 2)

            # Update residual and accumulate
            z_q_sum = z_q_sum + z_q_level
            residual = residual - z_q_level.detach()
            all_indices.append(indices)

        z_q = z_q_sum.reshape(B, T, self.code_dim)
        indices = torch.stack(all_indices, dim=-1).reshape(B, T, self.num_levels)

        # Straight-through estimator
        z_q = z_e + (z_q - z_e).detach()

        # Average losses across levels
        avg_commitment = total_commitment_loss / self.num_levels
        avg_codebook = total_codebook_loss / self.num_levels
        total_vq_loss = avg_commitment + avg_codebook

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=avg_commitment.item() if isinstance(avg_commitment, torch.Tensor) else avg_commitment,
            codebook_loss=avg_codebook.item() if isinstance(avg_codebook, torch.Tensor) else avg_codebook,
            aux_info={
                'total_loss': total_vq_loss,
                'beta': self.beta,
                'legacy': self.legacy,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        """Return the projected codebook for a level."""
        codebook = self._get_codebook(level)
        return self.embedding_projs[level](codebook)


# Import sinkhorn from opt_vq module for SimVQOptVQ
from .opt_vq import sinkhorn


class SimVQOptVQ(BaseQuantizer):
    """
    SimVQ + OptVQ: Combines frozen codebook projection with Sinkhorn assignment.

    NOTE: This is a SOFT variant - during training, uses weighted sum of codebook.
    Original OptVQ is discrete (hard lookup after Sinkhorn).

    For discrete OptVQ behavior, use OptVQ class instead.
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        beta: float = 0.25,
        legacy: bool = False,
        sinkhorn_iters: int = 5,
        sinkhorn_epsilon: float = 10.0,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            commitment_weight=beta,
        )

        self.beta = beta
        self.legacy = legacy
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_epsilon = sinkhorn_epsilon

        # Frozen base codebook (SimVQ style)
        codebook = torch.empty(num_codes, code_dim)
        nn.init.normal_(codebook, mean=0, std=code_dim ** -0.5)
        self.register_buffer('codebook', codebook)

        # Learnable projection applied to CODEBOOK
        self.embedding_proj = nn.Linear(code_dim, code_dim)

    def _normalize_cost(self, cost: torch.Tensor) -> torch.Tensor:
        """
        Normalize cost matrix before Sinkhorn (same as OptVQ).

        Prevents numerical instability in exp(-cost * epsilon).
        """
        # Standardize and shift to positive values
        cost = (cost - cost.mean()) / (cost.std() + 1e-6)
        cost = cost - cost.min()
        return cost

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Quantize with SimVQ projection and Sinkhorn-based soft assignment.

        During training: soft weighted sum (continuous)
        During inference: hard argmin (discrete)
        """
        B, T, D = z_e.shape
        z_flat = z_e.reshape(-1, D)

        # Project the CODEBOOK
        quant_codebook = self.embedding_proj(self.codebook)  # (K, D)

        # Compute L2 distances
        distances = torch.cdist(z_flat, quant_codebook, p=2.0)  # (B*T, K)

        if self.training:
            # Normalize cost before Sinkhorn to prevent numerical instability
            normalized_cost = self._normalize_cost(distances)
            # Sinkhorn for balanced soft assignment
            Q = sinkhorn(normalized_cost, n_iters=self.sinkhorn_iters, epsilon=self.sinkhorn_epsilon)
            z_q_flat = torch.matmul(Q, quant_codebook)  # Soft weighted sum!
            indices = Q.argmax(dim=-1)
        else:
            # Standard argmin during inference
            indices = torch.argmin(distances, dim=-1)
            z_q_flat = F.embedding(indices, quant_codebook)

        z_q = z_q_flat.reshape(B, T, D)
        indices = indices.reshape(B, T)

        # Loss computation matching SimVQ
        if not self.legacy:
            commitment_loss = self.beta * torch.mean((z_q.detach() - z_e) ** 2)
            codebook_loss = torch.mean((z_q - z_e.detach()) ** 2)
        else:
            commitment_loss = torch.mean((z_q.detach() - z_e) ** 2)
            codebook_loss = self.beta * torch.mean((z_q - z_e.detach()) ** 2)

        total_vq_loss = commitment_loss + codebook_loss

        # NOTE: NO STE for soft assignment!
        # During training: z_q is soft weighted sum (differentiable via Sinkhorn)
        # During inference: z_q is hard lookup (no gradients needed)
        # STE would break gradient flow from codebook_loss to embedding_proj!
        if not self.training:
            # Only apply STE during inference to match training behavior
            z_q = z_e + (z_q - z_e).detach()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=commitment_loss.item() if isinstance(commitment_loss, torch.Tensor) else commitment_loss,
            codebook_loss=codebook_loss.item() if isinstance(codebook_loss, torch.Tensor) else codebook_loss,
            aux_info={
                'total_loss': total_vq_loss,
                'beta': self.beta,
                'legacy': self.legacy,
            }
        )

    def get_codebook(self, _level: int = 0) -> torch.Tensor:
        """Return the projected codebook. Level ignored for single-level quantizer."""
        return self.embedding_proj(self.codebook)

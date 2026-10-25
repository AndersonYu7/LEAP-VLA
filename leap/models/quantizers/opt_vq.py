"""
OptVQ: Optimal Transport Vector Quantization (CVPR'24)
======================================================

Implementation of OptVQ from:
"OptVQ: Preventing Local Pitfalls in Vector Quantization via Optimal Transport"
(Li et al., CVPR 2024)

Reference implementation:
- https://github.com/Neur-IO/OptVQ/blob/master/src/optvq/models/quantizer.py

Key idea: Use Sinkhorn algorithm for balanced code assignment, preventing
the "rich get richer" collapse of standard VQ where only a few codes are used.

IMPORTANT: OptVQ is DISCRETE - Sinkhorn determines indices, then hard lookup.
For soft variants, see SimVQOptVQ in sim_vq.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseQuantizer, QuantizerOutput


def sinkhorn(cost: torch.Tensor, n_iters: int = 3, epsilon: float = 1.0) -> torch.Tensor:
    """
    Sinkhorn algorithm for optimal transport assignment.

    Reference: https://github.com/Neur-IO/OptVQ/blob/master/src/optvq/models/quantizer.py

    The algorithm iteratively normalizes rows and columns to find a
    doubly-stochastic matrix that minimizes transport cost while ensuring
    balanced assignments across all codes.

    Args:
        cost: Distance matrix (B, K) where B is batch size, K is codebook size
        n_iters: Number of Sinkhorn iterations (more = sharper assignment)
        epsilon: Temperature scaling (higher = sharper, lower = softer)

    Returns:
        Q: Assignment matrix (B, K) where each row sums to 1
    """
    # Initialize: Q = exp(-cost * epsilon)
    # Transpose to (K, B) for easier row/column operations
    Q = torch.exp(-cost * epsilon).t()  # (K, B)
    B = Q.size(1)
    K = Q.size(0)

    # Make the matrix sums to 1
    sum_Q = torch.sum(Q)
    Q = Q / (sum_Q + 1e-8)

    for _ in range(n_iters):
        # Normalize each row: total weight per prototype must be 1/K
        # This ensures each code is used equally
        sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
        Q = Q / (sum_of_rows + 1e-8)
        Q = Q / K

        # Normalize each column: total weight per sample must be 1/B
        # This ensures each sample gets equal total assignment
        Q = Q / (torch.sum(Q, dim=0, keepdim=True) + 1e-8)
        Q = Q / B

    # Scale so columns sum to 1 (each sample's assignments sum to 1)
    Q = Q * B
    return Q.t()  # (B, K)


class OptVQ(BaseQuantizer):
    """
    OptVQ: Optimal Transport Vector Quantization (CVPR'24).

    Uses Sinkhorn algorithm for balanced code assignment, preventing collapse.
    Still DISCRETE - Sinkhorn determines indices, then hard lookup.

    Reference: https://github.com/Neur-IO/OptVQ
    Paper: "OptVQ: Preventing Local Pitfalls in Vector Quantization via Optimal Transport"

    Key insight: Sinkhorn ensures each code is used equally across a batch,
    preventing the "rich get richer" collapse of standard VQ.

    Args:
        num_codes: Codebook size (default: 256)
        code_dim: Code dimension (default: 32)
        beta: Commitment loss weight (default: 0.25)
        epsilon: Sinkhorn temperature (default: 10.0, higher = sharper)
        n_iters: Sinkhorn iterations (default: 5)
        normalize_mode: Cost normalization ("all", "dim", "null")
        use_prob: Use multinomial sampling vs argmax during training
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        beta: float = 0.25,
        epsilon: float = 10.0,  # Original default
        n_iters: int = 5,  # Original default
        normalize_mode: str = "all",  # "all", "dim", "null"
        use_prob: bool = True,  # Use multinomial sampling vs argmax
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            commitment_weight=beta,
        )

        self.beta = beta
        self.epsilon = epsilon
        self.n_iters = n_iters
        self.normalize_mode = normalize_mode
        self.use_prob = use_prob

        # Learnable codebook (standard VQ style)
        self.embedding = nn.Embedding(num_codes, code_dim)
        nn.init.normal_(self.embedding.weight, std=code_dim ** -0.5)

    def _normalize_cost(self, cost: torch.Tensor) -> torch.Tensor:
        """
        Normalize cost matrix before Sinkhorn.

        Reference: https://github.com/Neur-IO/OptVQ/blob/master/src/optvq/models/quantizer.py

        Args:
            cost: Distance matrix (B*T, K)

        Returns:
            Normalized cost matrix
        """
        if self.normalize_mode == "all":
            # Standardize and shift to positive values
            cost = (cost - cost.mean()) / (cost.std() + 1e-6)
            cost = cost - cost.min()
        elif self.normalize_mode == "dim":
            # Divide by sqrt of dimension
            cost = cost / (self.code_dim ** 0.5)
        # "null" = no normalization
        return cost

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Quantize using Sinkhorn-based optimal transport assignment.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with z_q and indices
        """
        B, T, D = z_e.shape
        z_flat = z_e.reshape(-1, D)  # (B*T, D)

        codebook = self.embedding.weight  # (K, D)

        # Compute L2 distances
        distances = torch.cdist(z_flat, codebook, p=2.0)  # (B*T, K)

        # Sinkhorn for balanced assignment (NO gradients through Sinkhorn)
        with torch.no_grad():
            normalized_cost = self._normalize_cost(distances)
            Q = sinkhorn(normalized_cost, n_iters=self.n_iters, epsilon=self.epsilon)

        # Select indices (still discrete!)
        if self.training and self.use_prob:
            # Probabilistic sampling for exploration during training
            # Add small epsilon to max to ensure valid probability distribution
            max_q_id = torch.argmax(Q, dim=-1)
            Q_sample = Q.clone()
            Q_sample[torch.arange(Q.size(0), device=Q.device), max_q_id] += 1e-8
            indices = torch.multinomial(Q_sample, num_samples=1).squeeze(-1)
        else:
            # Deterministic argmax during inference
            indices = torch.argmax(Q, dim=-1)

        # Hard lookup (discrete!)
        z_q_flat = F.embedding(indices, codebook)  # (B*T, D)
        z_q = z_q_flat.reshape(B, T, D)
        indices = indices.reshape(B, T)

        # Loss: commitment + codebook (same as VQ-VAE)
        commitment_loss = self.beta * torch.mean((z_q.detach() - z_e) ** 2)
        codebook_loss = torch.mean((z_q - z_e.detach()) ** 2)
        total_vq_loss = commitment_loss + codebook_loss

        # Straight-through estimator: gradient flows through z_q
        z_q = z_e + (z_q - z_e).detach()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=commitment_loss.item(),
            codebook_loss=codebook_loss.item(),
            aux_info={
                'total_loss': total_vq_loss,
                'epsilon': self.epsilon,
                'n_iters': self.n_iters,
                'normalize_mode': self.normalize_mode,
            }
        )

    def get_codebook(self, _level: int = 0) -> torch.Tensor:
        """Return the codebook. Level ignored for single-level quantizer."""
        return self.embedding.weight


class OptRVQ(BaseQuantizer):
    """
    OptRVQ: OptVQ applied to Residual Vector Quantization structure.

    Each level uses Sinkhorn for balanced assignment, then quantizes the residual.

    Args:
        num_codes: Codebook size per level (default: 256)
        code_dim: Code dimension (default: 32)
        num_levels: Number of residual levels (default: 4)
        beta: Commitment loss weight (default: 0.25)
        epsilon: Sinkhorn temperature (default: 10.0)
        n_iters: Sinkhorn iterations (default: 5)
        normalize_mode: Cost normalization ("all", "dim", "null")
        use_prob: Use multinomial sampling during training
        share_codebook: Share codebook across levels (default: False)
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 4,
        beta: float = 0.25,
        epsilon: float = 10.0,
        n_iters: int = 5,
        normalize_mode: str = "all",
        use_prob: bool = True,
        share_codebook: bool = False,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=beta,
        )

        self.beta = beta
        self.epsilon = epsilon
        self.n_iters = n_iters
        self.normalize_mode = normalize_mode
        self.use_prob = use_prob
        self.share_codebook = share_codebook

        # Codebooks for each level (or shared)
        n_codebooks = 1 if share_codebook else num_levels
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_codes, code_dim)
            for _ in range(n_codebooks)
        ])
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, std=code_dim ** -0.5)

    def _get_codebook(self, level: int) -> torch.Tensor:
        idx = 0 if self.share_codebook else level
        return self.embeddings[idx].weight

    def _normalize_cost(self, cost: torch.Tensor) -> torch.Tensor:
        """Normalize cost matrix before Sinkhorn."""
        if self.normalize_mode == "all":
            cost = (cost - cost.mean()) / (cost.std() + 1e-6)
            cost = cost - cost.min()
        elif self.normalize_mode == "dim":
            cost = cost / (self.code_dim ** 0.5)
        return cost

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Residual quantization with OptVQ at each level.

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

            # Compute L2 distances
            distances = torch.cdist(residual, codebook, p=2.0)

            # Sinkhorn for balanced assignment
            with torch.no_grad():
                normalized_cost = self._normalize_cost(distances)
                Q = sinkhorn(normalized_cost, n_iters=self.n_iters, epsilon=self.epsilon)

            # Select indices
            if self.training and self.use_prob:
                max_q_id = torch.argmax(Q, dim=-1)
                Q_sample = Q.clone()
                Q_sample[torch.arange(Q.size(0), device=Q.device), max_q_id] += 1e-8
                indices = torch.multinomial(Q_sample, num_samples=1).squeeze(-1)
            else:
                indices = torch.argmax(Q, dim=-1)

            # Hard lookup
            z_q_level = F.embedding(indices, codebook)

            # Loss computation
            total_commitment_loss += self.beta * torch.mean((z_q_level.detach() - residual) ** 2)
            total_codebook_loss += torch.mean((z_q_level - residual.detach()) ** 2)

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
                'epsilon': self.epsilon,
                'n_iters': self.n_iters,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        """Return the codebook for a level."""
        return self._get_codebook(level)

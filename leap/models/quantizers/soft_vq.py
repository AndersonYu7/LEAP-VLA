"""
SoftVQ-VAE: Soft Vector Quantization (CVPR'25)
==============================================

Implementation of SoftVQ from:
"SoftVQ-VAE: Efficient 1-Dimensional Continuous Tokenizer"
(Chen et al., CVPR 2025)

Reference implementation:
- https://github.com/Hhhhhhao/continuous_tokenizer/blob/main/modelling/quantizers/softvq.py

Simplified for action sequences (single codebook only).
For multi-level residual quantization, use SoftRVQ or MSRQ.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseQuantizer, QuantizerOutput


def compute_entropy_loss(affinity, loss_type="softmax", temperature=0.01):
    """
    Compute entropy loss for codebook regularization.

    Original implementation from:
    https://github.com/Hhhhhhao/continuous_tokenizer/blob/main/modelling/quantizers/softvq.py#L116
    """
    flat_affinity = affinity.reshape(-1, affinity.shape[-1])
    flat_affinity = flat_affinity / temperature
    probs = F.softmax(flat_affinity, dim=-1)
    log_probs = F.log_softmax(flat_affinity + 1e-5, dim=-1)
    if loss_type == "softmax":
        target_probs = probs
    else:
        raise ValueError("Entropy loss {} not supported".format(loss_type))
    avg_probs = torch.mean(target_probs, dim=0)
    avg_entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-6))
    sample_entropy = -torch.mean(torch.sum(target_probs * log_probs, dim=-1))
    loss = sample_entropy - avg_entropy
    return loss


class SoftVQ(BaseQuantizer):
    """
    SoftVectorQuantizer - Simplified for action sequences (single codebook).

    Reference: https://github.com/Hhhhhhao/continuous_tokenizer/blob/main/modelling/quantizers/softvq.py
    Paper: https://arxiv.org/abs/2412.10958 (CVPR'25)

    Note: Original supports num_codebooks for image segmentation.
    For action sequences, we use single codebook (num_codebooks=1).
    For multi-level residual quantization, use SoftRVQ or MSRQ.
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        commitment_weight: float = 0.25,  # Not used (original vq_loss=0)
        entropy_loss_ratio: float = 0.01,
        temperature: float = 0.07,
        l2_norm: bool = True,  # Training default: --codebook-l2-norm=True
        show_usage: bool = False,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=1,
            commitment_weight=commitment_weight,
        )

        self.n_e = num_codes
        self.e_dim = code_dim
        self.entropy_loss_ratio = entropy_loss_ratio
        self.l2_norm = l2_norm
        self.show_usage = show_usage
        self.tau = temperature

        # Embedding: (n_e, e_dim)
        self.embedding = nn.Parameter(torch.randn(num_codes, code_dim))
        self.embedding.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

        if self.l2_norm:
            self.embedding.data = F.normalize(self.embedding.data, p=2, dim=-1)

        if self.show_usage:
            self.register_buffer("codebook_used", torch.zeros(65536))

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Soft quantization - single codebook version.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return indices

        Returns:
            QuantizerOutput with soft z_q
        """
        batch_size, seq_length, _ = z_e.shape

        # Apply L2 norm if needed
        embedding = F.normalize(self.embedding, p=2, dim=-1) if self.l2_norm else self.embedding
        z = F.normalize(z_e, p=2, dim=-1) if self.l2_norm else z_e

        # Flatten: (B, T, D) -> (B*T, D)
        z_flat = z.reshape(-1, self.e_dim)

        # IMPORTANT: embedding is DETACHED for logits computation
        logits = torch.matmul(z_flat, embedding.detach().t())  # (B*T, K)

        # Calculate probabilities with temperature
        probs = F.softmax(logits / self.tau, dim=-1)  # (B*T, K)

        # Quantize - embedding is NOT detached here (gradients flow)
        z_q_flat = torch.matmul(probs, embedding)  # (B*T, D)

        # Reshape back
        z_q = z_q_flat.view(batch_size, seq_length, self.e_dim)

        # Get indices
        indices = torch.argmax(probs, dim=-1).view(batch_size, seq_length)

        # Track codebook usage
        if self.show_usage and self.training:
            cur_len = min(indices.numel(), 65536)
            self.codebook_used[:-cur_len].copy_(self.codebook_used[cur_len:].clone())
            self.codebook_used[-cur_len:].copy_(indices.flatten()[:cur_len].float())

        # Calculate entropy loss if training
        entropy_loss = 0.0
        if self.training:
            entropy_loss = self.entropy_loss_ratio * compute_entropy_loss(logits)

        # Calculate metrics
        avg_probs = torch.mean(probs)
        max_probs = torch.mean(torch.max(probs, dim=-1)[0])

        with torch.no_grad():
            zq_z_cos = F.cosine_similarity(z_flat, z_q_flat, dim=-1).mean()

        return QuantizerOutput(
            z_q=z_q,
            z_e=z_e,
            indices=indices if return_indices else None,
            commitment_loss=0.0,  # Original sets vq_loss=0
            codebook_loss=0.0,
            attention_weights=probs.view(batch_size, seq_length, self.n_e),
            aux_info={
                'total_loss': entropy_loss,
                'entropy_loss': entropy_loss.item() if isinstance(entropy_loss, torch.Tensor) else entropy_loss,
                'avg_probs': avg_probs.item(),
                'max_probs': max_probs.item(),
                'zq_z_cos': zq_z_cos.item(),
                'temperature': self.tau,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        if self.l2_norm:
            return F.normalize(self.embedding, p=2, dim=-1)
        return self.embedding


class SoftRVQ(BaseQuantizer):
    """
    SoftRVQ: Multi-level Residual Soft Vector Quantization.

    Extends SoftVQ to multi-level residual structure (like RVQ/MSRQ).
    Uses fixed temperature (0.07) and L2 normalization like original SoftVQ.

    Difference from MSRQ:
    - Uses L2 normalization + cosine similarity (like SoftVQ)
    - Fixed temperature (not learnable)
    - No learnable scales

    Formula:
        Level 1: z_1 = soft_attend(z_e, codebook_1)
        Level 2: z_2 = soft_attend(residual_1, codebook_2)  where residual_1 = z_e - z_1
        ...
        Final:   z = z_1 + z_2 + ... + z_L
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 4,
        commitment_weight: float = 0.25,  # Not used
        entropy_loss_ratio: float = 0.01,
        temperature: float = 0.07,  # Fixed temperature like SoftVQ
        l2_norm: bool = True,
    ):
        super().__init__(
            num_codes=num_codes,
            code_dim=code_dim,
            num_levels=num_levels,
            commitment_weight=commitment_weight,
        )

        self.n_e = num_codes
        self.e_dim = code_dim
        self.entropy_loss_ratio = entropy_loss_ratio
        self.l2_norm = l2_norm
        self.tau = temperature

        # Codebooks for each level
        self.embeddings = nn.ParameterList([
            nn.Parameter(torch.randn(num_codes, code_dim))
            for _ in range(num_levels)
        ])

        # Initialize embeddings
        for emb in self.embeddings:
            emb.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)
            if self.l2_norm:
                emb.data = F.normalize(emb.data, p=2, dim=-1)

    def _soft_attend(
        self,
        z: torch.Tensor,
        level: int,
    ):
        """
        Soft attention over codebook at a single level.

        Args:
            z: (B, T, D) input tensor
            level: which level's codebook to use

        Returns:
            z_q: (B, T, D) soft-quantized output
            probs: (B, T, K) attention weights
            logits: (B*T, K) raw logits for entropy loss
        """
        B, T, D = z.shape

        # Get codebook with L2 norm
        embedding = F.normalize(self.embeddings[level], p=2, dim=-1) if self.l2_norm else self.embeddings[level]
        z_norm = F.normalize(z, p=2, dim=-1) if self.l2_norm else z

        # Flatten: (B, T, D) -> (B*T, D)
        z_flat = z_norm.reshape(-1, self.e_dim)

        # Cosine similarity (with detached embedding for logits)
        logits = torch.matmul(z_flat, embedding.detach().t())  # (B*T, K)

        # Soft attention with temperature
        probs = F.softmax(logits / self.tau, dim=-1)  # (B*T, K)

        # Weighted sum (embedding NOT detached - gradients flow)
        z_q_flat = torch.matmul(probs, embedding)  # (B*T, D)

        # Reshape back
        z_q = z_q_flat.view(B, T, self.e_dim)
        probs_reshaped = probs.view(B, T, self.n_e)

        return z_q, probs_reshaped, logits

    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Forward pass through SoftRVQ.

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
        all_probs = []
        all_logits = []

        for level in range(self.num_levels):
            # Soft attention over codebook
            z_q_level, probs, logits = self._soft_attend(residual, level)

            # Accumulate
            z_q_sum = z_q_sum + z_q_level
            all_probs.append(probs)
            all_logits.append(logits)

            # Update residual for next level
            residual = residual - z_q_level

        # Stack attention weights: (B, T, L, K)
        attention_weights = torch.stack(all_probs, dim=2)

        # Get top-1 indices for metrics
        indices = None
        if return_indices:
            indices = attention_weights.argmax(dim=-1)  # (B, T, L)

        # Calculate entropy loss (sum across levels)
        entropy_loss = torch.tensor(0.0, device=device)
        if self.training:
            for logits in all_logits:
                entropy_loss = entropy_loss + compute_entropy_loss(logits)
            entropy_loss = self.entropy_loss_ratio * entropy_loss / self.num_levels

        return QuantizerOutput(
            z_q=z_q_sum,
            z_e=z_e,
            indices=indices,
            commitment_loss=0.0,
            codebook_loss=0.0,
            attention_weights=attention_weights,
            aux_info={
                'total_loss': entropy_loss,
                'entropy_loss': entropy_loss.item() if isinstance(entropy_loss, torch.Tensor) else entropy_loss,
                'temperature': self.tau,
            }
        )

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        """Get codebook for a specific level."""
        if self.l2_norm:
            return F.normalize(self.embeddings[level], p=2, dim=-1)
        return self.embeddings[level]

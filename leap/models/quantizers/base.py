"""
Base Quantizer Class
====================

Abstract base class for all quantization methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class QuantizerOutput:
    """Standard output format for all quantizers."""
    z_q: torch.Tensor           # Quantized representation (B, T, D)
    z_e: torch.Tensor           # Encoder output before quantization (B, T, D)
    indices: Optional[torch.Tensor] = None  # Codebook indices (B, T) or (B, T, L) for RVQ
    commitment_loss: float = 0.0
    codebook_loss: float = 0.0
    entropy: Optional[torch.Tensor] = None  # Per-level entropy
    attention_weights: Optional[torch.Tensor] = None  # For soft methods (B, T, K) or (B, T, L, K)
    aux_info: Optional[Dict] = None  # Additional info for logging


class BaseQuantizer(nn.Module, ABC):
    """
    Abstract base class for all quantization methods.

    All quantizers must implement:
    - forward(): Main quantization forward pass
    - compute_metrics(): Compute utilization metrics
    """

    def __init__(
        self,
        num_codes: int = 256,
        code_dim: int = 32,
        num_levels: int = 1,
        commitment_weight: float = 0.25,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.num_levels = num_levels
        self.commitment_weight = commitment_weight

    @abstractmethod
    def forward(
        self,
        z_e: torch.Tensor,
        return_indices: bool = True,
    ) -> QuantizerOutput:
        """
        Quantize encoder output.

        Args:
            z_e: Encoder output (B, T, D)
            return_indices: Whether to return codebook indices

        Returns:
            QuantizerOutput with quantized representation and losses
        """
        pass

    def compute_metrics(self, output: QuantizerOutput) -> Dict[str, float]:
        """
        Compute utilization metrics from quantizer output.

        Returns:
            Dictionary with:
            - top1_utilization: Percentage of codes used (via hard assignment)
            - entropy_ratio: H(p) / log(K) * 100
            - effective_count: exp(H(p))
        """
        metrics = {}

        if output.indices is not None:
            # For discrete methods with indices
            indices = output.indices
            if indices.dim() == 2:
                # Single level: (B, T)
                indices = indices.unsqueeze(-1)  # (B, T, 1)

            # Compute per-level metrics
            B, T, L = indices.shape
            all_utilization = []
            all_entropy_ratio = []
            all_effective_count = []

            for level in range(L):
                level_indices = indices[:, :, level].reshape(-1)  # (B*T,)

                # Top-1 utilization: count unique codes
                unique_codes = torch.unique(level_indices)
                utilization = len(unique_codes) / self.num_codes * 100
                all_utilization.append(utilization)

                # Compute entropy from code histogram
                counts = torch.bincount(level_indices, minlength=self.num_codes).float()
                probs = counts / counts.sum()
                probs = probs[probs > 0]  # Remove zeros for log
                entropy = -torch.sum(probs * torch.log(probs)).item()
                max_entropy = torch.log(torch.tensor(self.num_codes, dtype=torch.float)).item()

                entropy_ratio = entropy / max_entropy * 100
                effective_count = torch.exp(torch.tensor(entropy)).item()

                all_entropy_ratio.append(entropy_ratio)
                all_effective_count.append(effective_count)

            # Average across levels
            metrics['top1_utilization'] = sum(all_utilization) / L
            metrics['entropy_ratio'] = sum(all_entropy_ratio) / L
            metrics['effective_count'] = sum(all_effective_count) / L

            # Per-level metrics
            for level in range(L):
                metrics[f'level{level}_utilization'] = all_utilization[level]
                metrics[f'level{level}_entropy_ratio'] = all_entropy_ratio[level]
                metrics[f'level{level}_effective_count'] = all_effective_count[level]

        elif output.attention_weights is not None:
            # For soft methods with attention weights
            attn = output.attention_weights
            if attn.dim() == 3:
                # Single level: (B, T, K)
                attn = attn.unsqueeze(2)  # (B, T, 1, K)

            B, T, L, K = attn.shape
            all_utilization = []
            all_top1_utilization = []
            all_entropy_ratio = []
            all_effective_count = []

            for level in range(L):
                level_attn = attn[:, :, level, :]  # (B, T, K)

                # Effective utilization: codes with attention > 10% of uniform
                # This matches test_stage1_checkpoint.py calculation
                avg_attn = level_attn.mean(dim=[0, 1])  # (K,)
                probs = avg_attn / avg_attn.sum()
                threshold = 1.0 / self.num_codes  # uniform = 1/K
                effective_codes = (probs > threshold * 0.1).sum().item()  # > 10% of uniform
                utilization = effective_codes / self.num_codes * 100
                all_utilization.append(utilization)

                # Also compute top-1 utilization for reference
                top1_indices = level_attn.argmax(dim=-1).reshape(-1)  # (B*T,)
                unique_codes = torch.unique(top1_indices)
                top1_util = len(unique_codes) / self.num_codes * 100
                all_top1_utilization.append(top1_util)

                # Compute entropy from averaged attention (soft distribution)
                probs_nonzero = probs[probs > 0]
                entropy = -torch.sum(probs_nonzero * torch.log(probs_nonzero)).item()
                max_entropy = torch.log(torch.tensor(self.num_codes, dtype=torch.float)).item()

                entropy_ratio = entropy / max_entropy * 100
                effective_count = torch.exp(torch.tensor(entropy)).item()

                all_entropy_ratio.append(entropy_ratio)
                all_effective_count.append(effective_count)

            # Average across levels
            metrics['top1_utilization'] = sum(all_utilization) / L  # Now uses effective utilization
            metrics['top1_argmax_utilization'] = sum(all_top1_utilization) / L  # Original argmax-based
            metrics['entropy_ratio'] = sum(all_entropy_ratio) / L
            metrics['effective_count'] = sum(all_effective_count) / L

            # Per-level metrics
            for level in range(L):
                metrics[f'level{level}_utilization'] = all_utilization[level]
                metrics[f'level{level}_top1_argmax'] = all_top1_utilization[level]
                metrics[f'level{level}_entropy_ratio'] = all_entropy_ratio[level]
                metrics[f'level{level}_effective_count'] = all_effective_count[level]

        return metrics

    def get_codebook(self, level: int = 0) -> torch.Tensor:
        """Get codebook embeddings for a specific level."""
        raise NotImplementedError("Subclass must implement get_codebook()")

    @property
    def total_codes(self) -> int:
        """Total number of codes across all levels."""
        return self.num_codes * self.num_levels

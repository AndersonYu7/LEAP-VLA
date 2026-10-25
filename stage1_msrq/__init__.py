"""
LEAP-VLA Stage 1: MSRQ Action Tokenizer Training

This package trains the MSRQ (Multi-Scale Residual Quantizer) action tokenizer
using a CNN + Transformer encoder/decoder architecture.

Architecture:
    actions (B, T, 7) -> Encoder (CNN+Transformer) -> z_e (B, T, 32)
    -> MSRQ (4-level residual quantization) -> z_q (B, T, 32)
    -> Decoder (Transformer+CNN) -> actions_pred (B, T, 7)

Loss:
    L1 reconstruction + entropy regularization
"""

from .config import Stage1MSRQConfig

__all__ = [
    "Stage1MSRQConfig",
]

__version__ = "1.0.0"

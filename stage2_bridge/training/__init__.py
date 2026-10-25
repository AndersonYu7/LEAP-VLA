"""
Training utilities for Latent Action Aligner Stage 2
"""

from .trainer import Stage2BridgeTrainer
from .losses import compute_bridge_losses

__all__ = [
    "Stage2BridgeTrainer",
    "compute_bridge_losses",
]

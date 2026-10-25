"""
Latent Action Aligner for MSRQ Latent Prediction (Stage 2)

This package implements a bridge architecture that predicts MSRQ latent codes (z_q)
from VLM features using the ActionQuery mechanism.

Key Features:
- ActionQuery tokens: Learnable embeddings inserted into VLM input
- Multi-layer feature extraction: Uses all 24 VLM transformer layers
- Bridge Attention: Combines C^R (raw), C^AQ (ActionQuery), and proprio
- Temporal Pooling: 56 tokens → 8 timesteps
- Soft Assignment: Per-level prototypical matching with fixed temperature
- Frozen Prototypes: Loaded from Stage 1 trained MSRQ codebook

Architecture:
    VLM (frozen) → C^R + C^AQ → Bridge Attention → Temporal Pooling →
    Per-Level Soft Assignment → z_q (4-level residual sum)

Training:
    Stage 1 Encoder (frozen) → z_gt
    Bridge (trainable) → z_q_pred
    Stage 1 Decoder (frozen) → actions_pred
    Loss = MSE(z_q_pred, z_gt) + λ * MAE(actions_pred, actions_gt)
"""

from .models.latent_action_aligner import LatentActionAligner
from .config import Stage2BridgeConfig

__all__ = [
    "LatentActionAligner",
    "Stage2BridgeConfig",
]

__version__ = "1.0.0"

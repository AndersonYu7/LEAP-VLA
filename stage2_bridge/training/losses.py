"""
Loss functions for Latent Action Aligner Stage 2
"""

import torch
import torch.nn.functional as F
from typing import Dict


def compute_bridge_losses(
    z_q_pred: torch.Tensor,
    z_gt: torch.Tensor,
    actions_pred: torch.Tensor,
    actions_gt: torch.Tensor,
    lambda_action: float = 1.0,
    lambda_cosine: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    Compute losses for Bridge Stage 2 training.

    Loss = loss_mse + lambda_cosine * loss_cosine + lambda_action * loss_action

    Args:
        z_q_pred: (B, T, code_dim) - predicted latent from bridge
        z_gt: (B, T, code_dim) - ground truth latent from Stage 1 encoder
        actions_pred: (B, T, action_dim) - reconstructed actions from Stage 1 decoder
        actions_gt: (B, T, action_dim) - ground truth actions
        lambda_action: Weight for action reconstruction loss
        lambda_cosine: Weight for cosine similarity loss

    Returns:
        Dictionary with all loss components
    """
    B = z_q_pred.shape[0]

    # 1. MSE loss on latent codes
    loss_mse = F.mse_loss(z_q_pred, z_gt)

    # 2. Per-timestep cosine similarity loss (direction alignment per action step)
    # z_q_pred/z_gt: (B, T, code_dim) -> cosine on dim=-1 -> (B, T)
    loss_cosine = 1.0 - F.cosine_similarity(z_q_pred, z_gt, dim=-1).mean()

    # 3. Action reconstruction loss (MAE)
    loss_action = F.l1_loss(actions_pred, actions_gt)

    # Total loss
    total_loss = loss_mse + lambda_cosine * loss_cosine + lambda_action * loss_action

    return {
        'total_loss': total_loss,
        'loss_mse': loss_mse,
        'loss_cosine': loss_cosine,
        'loss_action': loss_action,
    }


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute Mean Absolute Error."""
    return F.l1_loss(pred, target)


def compute_metrics(
    z_q_pred: torch.Tensor,
    z_gt: torch.Tensor,
    actions_pred: torch.Tensor,
    actions_gt: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute evaluation metrics.

    Args:
        z_q_pred: (B, T, code_dim)
        z_gt: (B, T, code_dim)
        actions_pred: (B, T, action_dim)
        actions_gt: (B, T, action_dim)

    Returns:
        Dictionary with metrics
    """
    with torch.no_grad():
        # Latent MAE
        z_q_mae = compute_mae(z_q_pred, z_gt).item()

        # Action MAE
        action_mae = compute_mae(actions_pred, actions_gt).item()

        # Per-dimension action MAE
        action_mae_per_dim = F.l1_loss(
            actions_pred, actions_gt, reduction='none'
        ).mean(dim=[0, 1]).cpu().tolist()

    return {
        'z_q_mae': z_q_mae,
        'action_mae': action_mae,
        'action_mae_per_dim': action_mae_per_dim,
    }

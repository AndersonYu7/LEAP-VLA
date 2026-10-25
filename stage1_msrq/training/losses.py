"""
Loss functions for Stage 1 MSRQ Training

MSRQ-only: L1 reconstruction + entropy regularization.
"""

from typing import Dict

import torch
import torch.nn.functional as F


def compute_stage1_losses(
    actions_pred: torch.Tensor,
    actions_gt: torch.Tensor,
    quantizer_output,
) -> Dict[str, torch.Tensor]:
    """
    Compute Stage 1 losses (MSRQ only).

    Args:
        actions_pred: (B, T, action_dim) reconstructed actions
        actions_gt: (B, T, action_dim) ground truth actions
        quantizer_output: QuantizerOutput from MSRQ

    Returns:
        Dictionary with:
        - total_loss: Total loss (Tensor, for backward)
        - loss_recon: L1 reconstruction loss (Tensor)
        - loss_entropy: Entropy regularization loss (Tensor)
    """
    # L1 reconstruction loss
    recon_loss = F.l1_loss(actions_pred, actions_gt)

    # Entropy regularization from MSRQ (already weighted by entropy_reg_weight)
    entropy_loss = torch.tensor(0.0, device=recon_loss.device)
    if quantizer_output.aux_info and 'total_loss' in quantizer_output.aux_info:
        aux_loss = quantizer_output.aux_info['total_loss']
        if isinstance(aux_loss, torch.Tensor):
            entropy_loss = aux_loss
        else:
            entropy_loss = torch.tensor(float(aux_loss), device=recon_loss.device)

    # Total loss
    total_loss = recon_loss + entropy_loss

    return {
        'total_loss': total_loss,
        'loss_recon': recon_loss,
        'loss_entropy': entropy_loss,
    }

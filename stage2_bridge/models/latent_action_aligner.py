"""
Latent Action Aligner for MSRQ Latent Prediction

Uses MLPResNet_Pro style action head.
Directly predicts continuous MSRQ latent codes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

from .action_head_msrq import MSRQActionHead
from .text_pooler import TextPooler


class LatentActionAligner(nn.Module):
    """
    Latent Action Aligner for MSRQ latent prediction.

    Architecture:
        1. VLM multi-layer features → Extract C_R (visual) and C_text (variable-length text)
        2. TextPooler: cross-attention pooling of text tokens → fixed k queries
        3. Layer-wise weighted aggregation of visual patches → pool to x₀ (B, 8, 896)
        4. MSRQActionHead with 24 blocks (each block does bridge attention for one VLM layer)
           - Each block: Cross-attn(h_a=text, h_t=Visual, p=Proprio)
        5. Output: z_q_pred (B, 8, 32)
    """

    def __init__(
        self,
        vlm_dim: int = 896,
        code_dim: int = 32,
        action_horizon: int = 8,
        num_patches: int = 256,
        num_vlm_layers: int = 24,
        proprio_dim: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_levels: int = 4,
        num_codes: int = 256,
        num_text_queries: int = 8,
        # Deprecated params kept for backward compat
        num_action_queries: int = 56,
    ):
        super().__init__()
        self.vlm_dim = vlm_dim
        self.code_dim = code_dim
        self.action_horizon = action_horizon
        self.num_patches = num_patches
        self.num_vlm_layers = num_vlm_layers
        self.proprio_dim = proprio_dim
        self.num_heads = num_heads
        self.num_text_queries = num_text_queries

        # Layer-wise weights for multi-layer aggregation (to create initial features x0)
        self.layer_weights = nn.Parameter(torch.ones(num_vlm_layers))

        # Learnable cross-attention text compression
        self.text_pooler = TextPooler(
            dim=vlm_dim,
            num_queries=num_text_queries,
            num_heads=num_heads,
            dropout=dropout,
        )

        # MSRQ Action Head: one bridge block per VLM layer (1-to-1)
        self.action_head = MSRQActionHead(
            input_dim=vlm_dim,
            hidden_dim=vlm_dim,
            code_dim=code_dim,
            action_horizon=action_horizon,
            num_blocks=num_vlm_layers,
            num_heads=num_heads,
            proprio_dim=proprio_dim,
            num_levels=num_levels,
            num_codes=num_codes,
        )

    def extract_features(
        self,
        multi_layer_hidden_states: torch.Tensor,  # (25, B, 256, 896)
        multi_layer_text: torch.Tensor,            # (25, B, N_text, 896)
    ) -> Dict[str, torch.Tensor]:
        """
        Extract C_R (visual) and C_text (text) from all VLM layers.

        Args:
            multi_layer_hidden_states: (num_layers, B, 256, vlm_dim)
                Visual patches from all layers (including embedding layer 0).
            multi_layer_text: (num_layers, B, N_text, vlm_dim)
                Text features from all layers (variable-length, padded).

        Returns:
            Dict with:
                - 'C_R': Visual patches (B, num_vlm_layers, 256, vlm_dim)
                - 'C_text': Text features (B, num_vlm_layers, N_text, vlm_dim)
        """
        # Skip embedding layer (layer 0), use only transformer layers (1-24)
        if multi_layer_hidden_states.shape[0] == self.num_vlm_layers + 1:
            C_R = multi_layer_hidden_states[1:]  # (24, B, 256, vlm_dim)
            C_text = multi_layer_text[1:]         # (24, B, N_text, vlm_dim)
        else:
            C_R = multi_layer_hidden_states
            C_text = multi_layer_text

        # Transpose to (B, 24, ...)
        C_R = C_R.transpose(0, 1)      # (B, 24, 256, vlm_dim)
        C_text = C_text.transpose(0, 1)  # (B, 24, N_text, vlm_dim)

        return {'C_R': C_R, 'C_text': C_text}

    def compute_x0_and_features(
        self,
        multi_layer_hidden_states: torch.Tensor,
        multi_layer_text: torch.Tensor = None,
        text_padding_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute initial action tokens x0 and conditioning features C_R, C_text.

        Steps 1-3 of forward(): extract_features + TextPooler + layer_weights aggregation.

        Args:
            multi_layer_hidden_states: (num_layers, B, 256, vlm_dim)
            multi_layer_text: (num_layers, B, N_text, vlm_dim)
            text_padding_mask: (B, N_text) - True at padded positions

        Returns:
            x0: (B, action_horizon, vlm_dim) - initial action tokens
            C_R: (B, num_vlm_layers, N_img, vlm_dim) - per-layer visual features
            C_text: (B, num_vlm_layers, k, vlm_dim) - per-layer pooled text features
        """
        # 1. Extract C_R and C_text from all layers
        features = self.extract_features(multi_layer_hidden_states, multi_layer_text)
        C_R = features['C_R']        # (B, 24, N_img, vlm_dim)
        C_text = features['C_text']  # (B, 24, N_text, vlm_dim)

        # 2. Compress variable-length text → fixed k tokens.
        B, L, N_text, D = C_text.shape
        C_text_flat = C_text.reshape(B * L, N_text, D)  # (B*24, N_text, D)

        # Expand padding mask for all layers
        if text_padding_mask is not None:
            mask_flat = text_padding_mask.unsqueeze(1).expand(-1, L, -1).reshape(B * L, N_text)
        else:
            mask_flat = None

        C_text_pooled = self.text_pooler(C_text_flat, key_padding_mask=mask_flat)  # (B*24, k, D)

        C_text = C_text_pooled.reshape(B, L, self.num_text_queries, D)             # (B, 24, k, D)

        # 3. x₀: layer-wise weighted aggregate of visual patches → pool to (B, 8, vlm_dim)
        weights = F.softmax(self.layer_weights, dim=0)                    # (24,)
        visual_aggregate = (C_R * weights.view(1, -1, 1, 1)).sum(dim=1)  # (B, N_img, vlm_dim)
        # Pool N_img patches into action_horizon groups: (B, 8, N_img/8, D) → mean → (B, 8, D)
        x0 = visual_aggregate.reshape(B, self.action_horizon, -1, self.vlm_dim).mean(dim=2)

        return x0, C_R, C_text

    def forward(
        self,
        multi_layer_hidden_states: torch.Tensor,
        proprio: torch.Tensor,
        multi_layer_text: torch.Tensor = None,
        text_padding_mask: torch.Tensor = None,
        aq_info: Optional[Dict] = None,  # Kept for backward compat, unused
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Forward pass through Latent Action Aligner.

        Args:
            multi_layer_hidden_states: (num_layers, B, 256, vlm_dim) - visual patches
            proprio: (B, proprio_dim)
            multi_layer_text: (num_layers, B, N_text, vlm_dim) - text features (variable-length, padded)
            text_padding_mask: (B, N_text) - True at padded positions
            aq_info: Deprecated, unused.

        Returns:
            z_q_pred: (B, action_horizon, code_dim)
            aux_info: Dict with auxiliary information
        """
        # Steps 1-3: compute x0 and conditioning features
        x0, C_R, C_text = self.compute_x0_and_features(
            multi_layer_hidden_states, multi_layer_text, text_padding_mask,
        )

        # 4. MSRQ Action Head
        z_q_pred = self.action_head(
            x0=x0,                           # (B, 8, vlm_dim)
            multi_layer_text=C_text,         # (B, N, k, vlm_dim)
            multi_layer_visual=C_R,          # (B, N, N_img, vlm_dim)
            proprio=proprio,
        )  # (B, 8, 32)

        # Auxiliary info
        aux_info = {
            'layer_weights': self.layer_weights.detach(),
        }

        return z_q_pred, aux_info

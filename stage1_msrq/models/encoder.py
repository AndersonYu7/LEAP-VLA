"""
Action Encoder: CNN (local) + Bidirectional Transformer (global)

Architecture:
    actions (B, T, D) -> CNN+GroupNorm -> pos_embed -> Transformer(Pre-LN) -> proj -> scale -> z_e
"""

import torch
import torch.nn as nn


class ActionEncoder(nn.Module):
    """
    BiCT Encoder: CNN (local) + Bidirectional Transformer (global).

    Architecture:
        actions (B, T, D) -> CNN+GroupNorm -> pos_embed -> Transformer(Pre-LN) -> proj -> [scale] -> z_e

    Key: Bidirectional attention gives ALL positions full context.
    """

    def __init__(
        self,
        action_dim: int = 7,
        code_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.code_dim = code_dim
        self.hidden_dim = hidden_dim

        # Local encoder: 1D CNN with GroupNorm
        self.local_encoder = nn.Sequential(
            nn.Conv1d(action_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
        )

        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Global encoder: Bidirectional Transformer with Pre-LN (norm_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.global_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, code_dim)

        # Learnable scale
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: (B, T, action_dim)
        Returns:
            z_e: (B, T, code_dim) - with global context
        """
        B, T, _ = actions.shape

        # Stage 1: Local encoding with CNN
        x = actions.transpose(1, 2)      # (B, action_dim, T)
        x = self.local_encoder(x)        # (B, hidden_dim, T)
        x = x.transpose(1, 2)            # (B, T, hidden_dim)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Stage 2: Global context with Bidirectional Transformer
        x = self.global_encoder(x)       # (B, T, hidden_dim)

        # Stage 3: Project to code_dim
        z_e = self.output_proj(x)        # (B, T, code_dim)

        # Learnable scale
        z_e = z_e * self.scale

        return z_e

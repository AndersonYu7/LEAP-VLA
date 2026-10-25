"""
Action Decoder: Bidirectional Transformer (global) + CNN (local)

Architecture:
    z_q (B, T, code_dim) -> proj -> pos_embed -> Transformer(Pre-LN) -> CNN+GroupNorm -> actions
"""

import torch
import torch.nn as nn


class ActionDecoder(nn.Module):
    """
    BiCT Decoder: Bidirectional Transformer (global) + CNN (local).

    Architecture:
        z_q (B, T, code_dim) -> proj -> pos_embed -> Transformer(Pre-LN) -> CNN+GroupNorm -> actions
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

        # Input projection
        self.input_proj = nn.Linear(code_dim, hidden_dim)

        # Positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        # Global decoder: Bidirectional Transformer with Pre-LN
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.global_decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)

        # Local decoder: 1D CNN with GroupNorm
        self.local_decoder = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, action_dim, kernel_size=3, padding=1, padding_mode="replicate"),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_q: (B, T, code_dim)
        Returns:
            actions_pred: (B, T, action_dim)
        """
        B, T, _ = z_q.shape

        # Project to hidden
        x = self.input_proj(z_q)         # (B, T, hidden_dim)

        # Add positional embedding
        x = x + self.pos_embedding[:, :T, :]

        # Global context with Bidirectional Transformer
        x = self.global_decoder(x)       # (B, T, hidden_dim)

        # Local refinement with CNN
        x = x.transpose(1, 2)            # (B, hidden_dim, T)
        x = self.local_decoder(x)        # (B, action_dim, T)
        actions_pred = x.transpose(1, 2) # (B, T, action_dim)

        return actions_pred

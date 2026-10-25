"""
TextPooler: Attention-based pooling for variable-length text tokens.

Learnable queries cross-attend to text tokens, producing fixed-size output.
Design follows DETR/Perceiver pattern with nn.Parameter queries.
"""

import torch
import torch.nn as nn


class TextPooler(nn.Module):
    """
    Compress variable-length text tokens into fixed k queries via cross-attention.

    Args:
        dim: Feature dimension (896 for InternVL3-1B)
        num_queries: Number of output queries (default 8, matches action_horizon)
        num_heads: Attention heads
        dropout: Attention dropout
    """
    def __init__(self, dim: int, num_queries: int = 8, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_queries = num_queries

        # Learnable queries — nn.Parameter, not nn.Embedding
        self.queries = nn.Parameter(torch.empty(1, num_queries, dim))
        nn.init.xavier_uniform_(self.queries)

        # Cross-attention: Q=queries, K=V=text_tokens
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        # Output LayerNorm
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, text_tokens: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            text_tokens: (B, N_text, dim) — variable-length text features
            key_padding_mask: (B, N_text) — True at padded positions

        Returns:
            pooled: (B, k, dim) — fixed-size text representation
        """
        B = text_tokens.shape[0]
        queries = self.queries.expand(B, -1, -1)  # (B, k, dim)

        pooled, _ = self.cross_attn(
            query=queries,
            key=text_tokens,
            value=text_tokens,
            key_padding_mask=key_padding_mask,
        )  # (B, k, dim)

        pooled = self.layer_norm(pooled)
        return pooled

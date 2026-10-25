"""
Action Head for MSRQ Latent Prediction

Based on the MLPResNet_Pro action-head architecture (self-contained; no external dep).
Adapted for predicting continuous MSRQ latent codes (z_q)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class RotaryPositionEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)"""
    def __init__(self, dim, base=10000):
        super().__init__()
        assert dim % 2 == 0, "RoPE head_dim must be an even number"
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len, device, dtype):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # (T, dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)            # (T, dim)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(q, k, cos, sin):
    """Apply RoPE to Q and K"""
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
    sin = sin.unsqueeze(0).unsqueeze(0)

    def rotate_half(x):
        x1 = x[..., ::2]   # Even
        x2 = x[..., 1::2]  # Odd
        return torch.stack((-x2, x1), dim=-1).reshape_as(x)

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class MLPResNetBlock_MSRQ(nn.Module):
    """
    MLPResNet block adapted for MSRQ latent prediction.

    Uses cross-attention with:
    - h_a: ActionQuery features from VLM layer
    - h_t: Visual features from VLM layer
    - p: Proprio features
    """
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

        # Q (from x only)
        self.q_proj = nn.Linear(dim, dim)

        # Self-Attention: K, V
        self.k_self = nn.Linear(dim, dim)
        self.v_self = nn.Linear(dim, dim)

        # Adapter (ActionQuery) cross-attention: K, V
        self.k_adapter = nn.Linear(dim, dim)
        self.v_adapter = nn.Linear(dim, dim)

        # Task (Visual) cross-attention: K, V
        self.k_task = nn.Linear(dim, dim)
        self.v_task = nn.Linear(dim, dim)

        self.o_proj = nn.Linear(dim, dim)

        # Gating for task attention
        self.gating_factor = nn.Parameter(torch.zeros(1))

        # RoPE
        self.rope = RotaryPositionEmbedding(self.head_dim)

    def forward(self, x, h_a=None, h_t=None, p=None):
        """
        Args:
            x: (B, T, dim) - main input
            h_a: (B, K_a, dim) - ActionQuery features
            h_t: (B, K_t, dim) - Visual features
            p: (B, 1, dim) - Proprio features
        """
        g = self.gating_factor
        ratio_g = torch.tanh(g)

        # Concat h_a and p (if p exists)
        if p is not None:
            h_adapter = torch.cat((h_a, p), dim=1) if h_a is not None else p
        else:
            h_adapter = h_a

        h_task = h_t
        B, T, C = x.shape
        K_a = h_adapter.size(1) if h_adapter is not None else 0
        K_t = h_task.size(1) if h_task is not None else 0

        # Q from x
        q_1 = self.q_proj(x)

        # Self tokens
        k_tokens = self.k_self(x)
        v_tokens = self.v_self(x)

        # Adapter tokens
        k_adapter = self.k_adapter(h_adapter)
        v_adapter = self.v_adapter(h_adapter)

        # Task tokens
        k_task = self.k_task(h_task)
        v_task = self.v_task(h_task)

        # Reshape to multi-head
        def reshape_heads(t, B, L):
            return t.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q_1 = reshape_heads(q_1, B, T)
        k_tokens, v_tokens = reshape_heads(k_tokens, B, T), reshape_heads(v_tokens, B, T)
        k_adapter, v_adapter = reshape_heads(k_adapter, B, K_a), reshape_heads(v_adapter, B, K_a)
        k_task, v_task = reshape_heads(k_task, B, K_t), reshape_heads(v_task, B, K_t)

        # RoPE
        cos_main, sin_main = self.rope(seq_len=T, device=x.device, dtype=x.dtype)
        q_1, k_tokens = apply_rope(q_1, k_tokens, cos_main, sin_main)

        cos_a, sin_a = self.rope(seq_len=K_a, device=x.device, dtype=x.dtype)
        _, k_adapter = apply_rope(k_adapter, k_adapter, cos_a, sin_a)

        cos_t, sin_t = self.rope(seq_len=K_t, device=x.device, dtype=x.dtype)
        _, k_task = apply_rope(k_task, k_task, cos_t, sin_t)

        # Attention scores
        attn_scores = [torch.matmul(q_1, k_tokens.transpose(-2, -1))]
        attn_scores.append(torch.matmul(q_1, k_adapter.transpose(-2, -1)))
        attn_scores.append(torch.matmul(q_1, k_task.transpose(-2, -1)) * ratio_g)
        attn_scores = torch.cat(attn_scores, dim=-1) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(attn_scores, dim=-1)

        # Combine V
        v_combined = torch.cat([v_tokens, v_adapter, v_task], dim=2)

        output = torch.matmul(attn_weights, v_combined)
        output = output.transpose(1, 2).contiguous().view(B, T, C)
        output = self.o_proj(output)

        # Residual + FFN
        x = self.ffn(output + x)
        return x


class ProprioProjector(nn.Module):
    """
    Projects proprio state inputs into the hidden space.

    2-layer MLP with GELU activation.
    """
    def __init__(self, proprio_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.hidden_dim = hidden_dim

        self.fc1 = nn.Linear(self.proprio_dim, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.act_fn = nn.GELU()

    def forward(self, proprio: torch.Tensor) -> torch.Tensor:
        # proprio: (B, proprio_dim)
        projected = self.fc1(proprio)
        projected = self.act_fn(projected)
        projected = self.fc2(projected)
        return projected  # (B, hidden_dim)


class MSRQActionHead(nn.Module):
    """
    Action head for MSRQ latent prediction.

    Takes visual-pooled x0 and VLM multi-layer features (text + visual),
    predicts continuous z_q latent codes. Block i reads VLM layer i, and the
    output is an attention over the frozen MSRQ prototypes of each level.
    """
    def __init__(
        self,
        input_dim: int = 896,  # VLM hidden dim
        hidden_dim: int = 896,
        code_dim: int = 32,    # MSRQ latent dim
        action_horizon: int = 8,
        num_blocks: int = 24,  # Number of bridge blocks (1-to-1 with VLM layers)
        num_heads: int = 8,
        proprio_dim: int = 8,  # Proprio dimension (default for LIBERO)
        num_levels: int = 4,
        num_codes: int = 256,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.code_dim = code_dim
        self.action_horizon = action_horizon
        self.num_blocks = num_blocks
        self.proprio_dim = proprio_dim
        self.num_levels = num_levels

        # Input projection: x0 is (B, 8, input_dim) from visual patch pooling
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()

        # Proprio projector (2-layer MLP)
        # Defined in __init__ so it's a proper nn.Module and gets trained!
        self.proprio_proj = ProprioProjector(proprio_dim=proprio_dim, hidden_dim=hidden_dim)

        # MLPResNet blocks
        self.mlp_resnet_blocks = nn.ModuleList([
            MLPResNetBlock_MSRQ(dim=hidden_dim, num_heads=num_heads)
            for _ in range(num_blocks)
        ])

        # Output projection
        self.layer_norm2 = nn.LayerNorm(hidden_dim)

        # Attention-based output: per-level heads over frozen MSRQ prototypes
        self.level_heads = nn.ModuleList([
            nn.Linear(hidden_dim, num_codes) for _ in range(num_levels)
        ])
        # Frozen MSRQ buffers registered later via register_msrq_components()

    def register_msrq_components(self, prototypes, temperatures, scales):
        """Register frozen MSRQ prototypes/tau/scales as non-trainable buffers."""
        for l in range(self.num_levels):
            self.register_buffer(f'proto_{l}', prototypes[l].detach().clone())
            self.register_buffer(f'tau_{l}', temperatures[l].detach().clone())
            self.register_buffer(f'scale_{l}', scales[l].detach().clone())

    def forward(
        self,
        x0: torch.Tensor,                    # (B, 8, input_dim) - visual patch pool
        multi_layer_text: torch.Tensor,       # (B, 24, k, input_dim) - pooled text per layer
        multi_layer_visual: torch.Tensor,     # (B, 24, 256, input_dim) - Visual from all layers
        proprio: Optional[torch.Tensor] = None,  # (B, proprio_dim)
    ) -> torch.Tensor:
        """
        Args:
            x0: Initial features from visual patch pooling (B, 8, input_dim)
            multi_layer_text: Pooled text features per VLM layer (B, 24, k, input_dim)
            multi_layer_visual: Visual features from all VLM layers (B, 24, 256, input_dim)
            proprio: Proprioception features (B, proprio_dim)

        Returns:
            z_q_pred: (B, action_horizon, code_dim)
        """
        # Input projection: x0 is already (B, 8, input_dim)
        x = self.layer_norm1(x0)
        x = self.fc1(x)  # (B, 8, hidden_dim)
        x = self.relu(x)

        # Project proprio if provided (using trained ProprioProjector)
        if proprio is not None:
            p_features = self.proprio_proj(proprio).unsqueeze(1)  # (B, 1, hidden_dim)
        else:
            p_features = None

        # Pass through MLPResNet blocks: block i reads layer i
        for i, block in enumerate(self.mlp_resnet_blocks):
            h_text = multi_layer_text[:, i, :, :]    # (B, k, d)
            h_t = multi_layer_visual[:, i, :, :]     # (B, N_img, d)
            # Block: h_a=h_text reuses adapter K/V projections
            x = block(x, h_a=h_text, h_t=h_t, p=p_features)

        x = self.layer_norm2(x)

        # Per-level attention over frozen MSRQ prototypes, summed residually
        B, T, _ = x.shape
        z_q = torch.zeros(B, T, self.code_dim, device=x.device, dtype=x.dtype)
        for l in range(self.num_levels):
            logits = self.level_heads[l](x)                          # (B, T, num_codes)
            tau = getattr(self, f'tau_{l}')
            attn = F.softmax(logits / tau, dim=-1)                   # (B, T, num_codes)
            proto = getattr(self, f'proto_{l}')                      # (num_codes, code_dim)
            scale = getattr(self, f'scale_{l}')                      # (1,)
            z_q = z_q + torch.matmul(attn, proto) * scale            # (B, T, code_dim)
        return z_q

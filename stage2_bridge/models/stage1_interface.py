"""
Stage 1 MSRQ Models Interface

Loads and manages frozen Stage 1 encoder and decoder from checkpoint.
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional
import sys


class Stage1MSRQModels:
    """
    Wrapper for Stage 1 MSRQ models (encoder, quantizer, decoder).

    All models are frozen and used only for inference:
    - Encoder: actions → z_e → z_gt (via MSRQ)
    - Decoder: z_q_pred → actions_pred
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        action_dim: int = 7,
        action_horizon: int = 8,
        code_dim: int = 32,
        num_codes: int = 256,
        num_levels: int = 4,
    ):
        """
        Initialize Stage 1 models from checkpoint.

        Args:
            checkpoint_path: Path to Stage 1 checkpoint (.pt file)
            device: Device to load models on
            action_dim: Action dimension
            action_horizon: Action horizon
            code_dim: Code dimension
            num_codes: Number of prototypes per level
            num_levels: Number of MSRQ levels
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self.action_dim = action_dim
        self.action_horizon = action_horizon

        print(f"\n[Stage1Models] Loading from {checkpoint_path}")

        # Load checkpoint
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # Auto-detect config from config.json next to checkpoint, otherwise use provided defaults
        config_path = self.checkpoint_path.parent / 'config.json'
        if config_path.exists():
            import json
            with open(config_path) as f:
                ckpt_config = json.load(f)
            self.code_dim = ckpt_config.get('code_dim', code_dim)
            self.num_codes = ckpt_config.get('num_codes', num_codes)
            self.num_levels = ckpt_config.get('num_levels', num_levels)
            print(f"  [Auto-detected from config.json] code_dim={self.code_dim}, num_codes={self.num_codes}, num_levels={self.num_levels}")
        else:
            self.code_dim = code_dim
            self.num_codes = num_codes
            self.num_levels = num_levels

        # Initialize models
        self._init_models(checkpoint)

        # Freeze all parameters
        self._freeze_models()

        print("[Stage1Models] All models loaded and frozen!")

    def _init_models(self, checkpoint: dict):
        """Initialize encoder, quantizer, and decoder from checkpoint."""

        # Import from stage1_msrq package (same architecture as ablation1_quantization.py)
        from stage1_msrq.models import ActionEncoder, ActionDecoder
        from leap.models.quantizers.msrq import MSRQ

        # 1. Encoder
        print("  Loading encoder...")
        self.encoder = ActionEncoder(
            action_dim=self.action_dim,
            code_dim=self.code_dim,
            hidden_dim=512,  # Match Stage 1 default
            num_layers=4,
            num_heads=8,
            dropout=0.1,
        ).to(self.device)

        encoder_state_dict = {
            k.replace('encoder.', ''): v
            for k, v in checkpoint.items()
            if k.startswith('encoder.')
        }

        # Fix key names for compatibility with old checkpoint format
        # Old format: local_0, global_layers.X
        # New format: local_encoder.0, global_encoder.layers.X
        fixed_encoder_state_dict = {}
        for k, v in encoder_state_dict.items():
            # Fix local encoder keys
            if k.startswith('local_'):
                k = k.replace('local_', 'local_encoder.')
            # Fix global encoder keys
            elif k.startswith('global_layers.'):
                k = k.replace('global_layers.', 'global_encoder.layers.')
            fixed_encoder_state_dict[k] = v

        self.encoder.load_state_dict(fixed_encoder_state_dict)
        print(f"    Loaded {len(encoder_state_dict)} encoder parameters")

        # 2. Quantizer (MSRQ)
        print("  Loading quantizer...")
        self.quantizer = MSRQ(
            num_codes=self.num_codes,
            code_dim=self.code_dim,
            num_levels=self.num_levels,
        ).to(self.device)

        quantizer_state_dict = {
            k.replace('quantizer.', ''): v
            for k, v in checkpoint.items()
            if k.startswith('quantizer.')
        }
        self.quantizer.load_state_dict(quantizer_state_dict)
        print(f"    Loaded {len(quantizer_state_dict)} quantizer parameters")

        # 3. Decoder
        print("  Loading decoder...")
        self.decoder = ActionDecoder(
            action_dim=self.action_dim,
            code_dim=self.code_dim,
            hidden_dim=512,  # Match Stage 1 default
            num_layers=4,
            num_heads=8,
            dropout=0.1,
        ).to(self.device)

        decoder_state_dict = {
            k.replace('decoder.', ''): v
            for k, v in checkpoint.items()
            if k.startswith('decoder.')
        }

        # Fix key names for compatibility with old checkpoint format
        # Old format: local_0, global_layers.X
        # New format: local_decoder.0, global_decoder.layers.X
        fixed_decoder_state_dict = {}
        for k, v in decoder_state_dict.items():
            # Fix local decoder keys
            if k.startswith('local_'):
                k = k.replace('local_', 'local_decoder.')
            # Fix global decoder keys
            elif k.startswith('global_layers.'):
                k = k.replace('global_layers.', 'global_decoder.layers.')
            fixed_decoder_state_dict[k] = v

        self.decoder.load_state_dict(fixed_decoder_state_dict)
        print(f"    Loaded {len(decoder_state_dict)} decoder parameters")

    def _freeze_models(self):
        """Freeze all Stage 1 models."""
        self.encoder.eval()
        self.quantizer.eval()
        self.decoder.eval()

        for param in self.encoder.parameters():
            param.requires_grad = False

        for param in self.quantizer.parameters():
            param.requires_grad = False

        for param in self.decoder.parameters():
            param.requires_grad = False

    def to(self, device):
        """Move all models to device."""
        self.device = device
        self.encoder.to(device)
        self.quantizer.to(device)
        self.decoder.to(device)
        return self

    @torch.no_grad()
    def encode(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Encode actions to latent codes (z_gt).

        Args:
            actions: (B, T, action_dim)

        Returns:
            z_gt: (B, T, code_dim)
        """
        # Encoder: actions → z_e
        z_e = self.encoder(actions)  # (B, T, code_dim)

        # MSRQ: z_e → z_q
        quantizer_output = self.quantizer(z_e)  # Returns QuantizerOutput object
        z_q = quantizer_output.z_q  # (B, T, code_dim)

        return z_q

    @torch.no_grad()
    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Decode latent codes to actions (no gradient).

        Args:
            z_q: (B, T, code_dim)

        Returns:
            actions: (B, T, action_dim)
        """
        actions = self.decoder(z_q)
        return actions

    def decode_with_grad(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Decode latent codes to actions with gradient flow.

        Decoder parameters remain frozen (requires_grad=False),
        but gradients flow through the decoder back to z_q,
        allowing action-space loss to guide Bridge training.

        Args:
            z_q: (B, T, code_dim)

        Returns:
            actions: (B, T, action_dim)
        """
        actions = self.decoder(z_q)
        return actions

    def get_msrq_components(self):
        """Return frozen MSRQ prototypes, temperatures, and scales."""
        prototypes = [self.quantizer.prototypes[l].data for l in range(self.num_levels)]
        temperatures = [self.quantizer.get_temperature(l).data for l in range(self.num_levels)]
        scales = [self.quantizer.level_scales[l].data for l in range(self.num_levels)]
        return prototypes, temperatures, scales

    @torch.no_grad()
    def forward(self, actions: torch.Tensor) -> tuple:
        """
        Full forward pass: actions → z_gt, actions_recon.

        Args:
            actions: (B, T, action_dim)

        Returns:
            z_gt: (B, T, code_dim)
            actions_recon: (B, T, action_dim)
        """
        z_gt = self.encode(actions)
        actions_recon = self.decode(z_gt)
        return z_gt, actions_recon

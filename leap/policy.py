"""
policy.py

Standalone LEAP-VLA policy: load a trained checkpoint and predict an action chunk from
image(s) + a language instruction (+ optional proprioception), without any simulator.

The loading / normalization / inference steps mirror
experiments/robot/libero/run_libero_eval_bridge_stage2.py, so predictions match the
benchmark evaluation for the same inputs.

    from leap.policy import LEAPPolicy
    policy = LEAPPolicy("/path/to/bridge_ckpt", "/path/to/stage1/best.pt")
    actions = policy.predict([third_person_img, wrist_img], "put the bowl on the plate")  # (8, 7)
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]
ImageLike = Union[str, Path, Image.Image, np.ndarray]


def load_dataset_statistics(checkpoint_path: Path, unnorm_key: Optional[str] = None):
    """Return the statistics dict for `unnorm_key` from <checkpoint>/dataset_statistics.json."""
    stats_file = checkpoint_path / "dataset_statistics.json"
    if not stats_file.exists():
        logger.warning(f"No dataset_statistics.json found at {checkpoint_path}; actions stay in [-1, 1]")
        return None, None
    with open(stats_file) as f:
        stats = json.load(f)
    if not stats:
        return None, None
    if unnorm_key is None:
        if len(stats) > 1:
            logger.warning(f"Several stats keys {list(stats)}; using '{next(iter(stats))}' (set unnorm_key)")
        unnorm_key = next(iter(stats))
    elif unnorm_key not in stats and f"{unnorm_key}_no_noops" in stats:
        unnorm_key = f"{unnorm_key}_no_noops"
    if unnorm_key not in stats:
        raise KeyError(f"unnorm_key '{unnorm_key}' not in dataset_statistics.json (available: {list(stats)})")
    return stats[unnorm_key], unnorm_key


def denormalize_actions(actions: np.ndarray, stats: dict) -> np.ndarray:
    """Denormalize actions from [-1, 1] to the original range (BOUNDS_Q99, masked dims only)."""
    if stats is None:
        return actions
    action_stats = stats.get("action", stats)
    low = np.array(action_stats.get("q01", action_stats.get("min", [-1] * 7)))
    high = np.array(action_stats.get("q99", action_stats.get("max", [1] * 7)))
    mask = action_stats.get("mask", [True] * 6 + [False])
    denorm = actions.copy()
    for dim in range(len(mask)):
        if mask[dim]:
            denorm[..., dim] = (actions[..., dim] + 1) / 2 * (high[dim] - low[dim]) + low[dim]
    return denorm


def normalize_proprio(proprio: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize proprio to [-1, 1] with BOUNDS_Q99 (same as RLDS training)."""
    if stats is None or stats.get("proprio") is None:
        return proprio
    low = np.array(stats["proprio"]["q01"])
    high = np.array(stats["proprio"]["q99"])
    return np.clip(2 * (proprio - low) / (high - low + 1e-8) - 1, -1, 1)


def to_pil(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype(np.uint8)).convert("RGB")
    return Image.open(image).convert("RGB")


class LEAPPolicy:
    """InternVL3 (+LoRA) -> LatentActionAligner -> frozen Stage-1 MSRQ decoder."""

    def __init__(
        self,
        bridge_checkpoint: PathLike,
        stage1_checkpoint: PathLike,
        unnorm_key: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        resize_size: int = 224,
        action_dim: int = 7,
    ):
        from leap.models.vlms.internvl3 import InternVL3
        from stage2_bridge.models import LatentActionAligner, Stage1MSRQModels

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.resize_size = resize_size
        checkpoint_path = Path(bridge_checkpoint)

        config_file = checkpoint_path / "config.json"
        cfg = json.load(open(config_file)) if config_file.exists() else {}
        if not cfg:
            logger.warning(f"No config.json found at {config_file}, using defaults")
        code_dim = cfg.get("code_dim", 32)
        action_horizon = cfg.get("action_horizon", 8)
        num_levels = cfg.get("num_levels", 4)
        num_codes = cfg.get("num_codes", 256)
        self.proprio_dim = cfg.get("proprio_dim", 8)

        # 1. VLM (+ LoRA)
        vlm_model_name = cfg.get("vlm_model_name", "OpenGVLab/InternVL3-1B-hf")
        logger.info(f"[1/3] Loading InternVL3 from {vlm_model_name}")
        self.vlm = InternVL3(model_name=vlm_model_name, device=self.device, dtype=torch.bfloat16,
                             attn_implementation=cfg.get("attn_implementation", None))
        lora_dir = checkpoint_path / "vlm_lora"
        if (lora_dir / "adapter_config.json").exists():
            from peft import PeftModel
            self.vlm.model = PeftModel.from_pretrained(self.vlm.model, lora_dir, is_trainable=False)
            logger.info(f"  LoRA applied from {lora_dir}")
        else:
            logger.warning(f"  No LoRA weights found at {lora_dir}")
        self.vlm.eval()

        # 2. Stage-1 MSRQ (frozen prototypes + decoder)
        logger.info(f"[2/3] Loading Stage-1 MSRQ from {stage1_checkpoint}")
        self.stage1 = Stage1MSRQModels(checkpoint_path=stage1_checkpoint, device=self.device,
                                       action_dim=action_dim, action_horizon=action_horizon,
                                       code_dim=code_dim, num_codes=num_codes, num_levels=num_levels)

        # 3. Latent Action Aligner
        logger.info(f"[3/3] Loading LatentActionAligner from {checkpoint_path}")
        self.aligner = LatentActionAligner(
            vlm_dim=cfg.get("vlm_dim", 896), code_dim=code_dim, action_horizon=action_horizon,
            num_patches=cfg.get("num_patches", 256), num_vlm_layers=cfg.get("num_vlm_layers", 24),
            proprio_dim=self.proprio_dim, num_heads=cfg.get("num_heads", 8), dropout=cfg.get("dropout", 0.1),
            num_text_queries=cfg.get("num_text_queries", 8), num_levels=num_levels, num_codes=num_codes,
        ).to(self.device)
        self.aligner.action_head.register_msrq_components(*self.stage1.get_msrq_components())
        model_file = checkpoint_path / "bridge.pt"
        if not model_file.exists():
            model_file = checkpoint_path / "model.pt"
        state_dict = torch.load(model_file, map_location=self.device, weights_only=False)
        state_dict = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state_dict.items()}
        missing, unexpected = self.aligner.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            logger.warning(f"  Missing keys: {len(missing)}, unexpected keys: {len(unexpected)}")
        self.aligner.eval()

        self.stats, self.unnorm_key = load_dataset_statistics(checkpoint_path, unnorm_key)
        logger.info(f"Ready (action stats: {self.unnorm_key})")

    @torch.no_grad()
    def predict(
        self,
        images: Sequence[ImageLike],
        instruction: str,
        proprio: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """
        Args:
            images: [third-person, wrist] images (the models were trained with both views).
            instruction: natural-language task instruction.
            proprio: robot state, e.g. LIBERO = eef pos (3) + axis-angle (3) + gripper qpos (2).
                     Zeros are used if omitted.
        Returns:
            (action_horizon, 7) array: per step [dx, dy, dz, droll, dpitch, dyaw, gripper],
            de-normalized with the checkpoint's dataset statistics (gripper in [0, 1], 1 = open).
        """
        pil_images: List[Image.Image] = [
            to_pil(im).resize((self.resize_size, self.resize_size), Image.BILINEAR) for im in images
        ]
        proprio = np.zeros(self.proprio_dim) if proprio is None else np.asarray(proprio, dtype=np.float64)

        hidden_states, token_info = self.vlm.extract_all_layers(pil_images, instruction)
        image_feats = hidden_states[:, :, token_info["image_mask"][0], :].float()
        text_feats = hidden_states[:, :, token_info["text_mask"][0], :].float()
        proprio_t = torch.tensor(normalize_proprio(proprio, self.stats), dtype=torch.float32).unsqueeze(0).to(self.device)

        z_q_pred, _ = self.aligner(image_feats, proprio_t, multi_layer_text=text_feats)
        actions = self.stage1.decode(z_q_pred).cpu().numpy()[0]
        return denormalize_actions(actions, self.stats)

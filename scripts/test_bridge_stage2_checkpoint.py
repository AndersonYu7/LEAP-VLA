"""
Test Bridge Stage 2 checkpoint - Verify InternVL3 + LatentActionAligner prediction quality.

This script tests the Bridge Stage 2 inference pipeline:
1. Load images from RLDS dataset
2. Use InternVL3 (+ LoRA) to extract multi-layer hidden states
3. Use LatentActionAligner to predict z_q_pred
4. Use Stage1 MSRQ Decoder to decode actions
5. Compare predicted actions vs GT actions
6. Analyze z_q_pred vs z_gt (Stage1-encoded GT)

Usage:
    python scripts/test_bridge_stage2_checkpoint.py \
        --bridge_checkpoint outputs/.../final \
        --stage1_checkpoint outputs/.../best.pt \
        --dataset_name libero_spatial_no_noops \
        --num_tasks 5 --episodes_per_task 2 \
        --output_dir outputs/bridge_stage2_test
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import cv2
import logging

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# ============================================================
# 1. Args
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Test Bridge Stage 2 checkpoint")

    # Model paths
    parser.add_argument("--bridge_checkpoint", type=str, required=True,
                        help="Stage 2 checkpoint directory (contains bridge.pt/model.pt + config.json)")
    parser.add_argument("--stage1_checkpoint", type=str, required=True,
                        help="Stage 1 MSRQ checkpoint (.pt file)")
    parser.add_argument("--vlm_model_name", type=str, default="OpenGVLab/InternVL3-1B-hf",
                        help="InternVL3 model name/path")

    # Dataset
    parser.add_argument("--data_dir", type=str,
                        default="datasets/modified_libero_rlds")
    parser.add_argument("--dataset_name", type=str, default="libero_spatial_no_noops")
    parser.add_argument("--num_tasks", type=int, default=10,
                        help="Number of different tasks to test")
    parser.add_argument("--episodes_per_task", type=int, default=2,
                        help="Number of episodes per task")

    # Output
    parser.add_argument("--output_dir", type=str, default="outputs/bridge_stage2_test")

    # Inference settings
    parser.add_argument("--center_crop", action="store_true", default=True,
                        help="Center crop images (match training RandomResizedCrop)")
    parser.add_argument("--no_center_crop", action="store_true",
                        help="Disable center crop")
    parser.add_argument("--num_images_in_input", type=int, default=2,
                        help="Number of images (1=primary only, 2=primary+wrist)")
    parser.add_argument("--save_video", action="store_true", default=True,
                        help="Save episode videos with action overlay")
    parser.add_argument("--no_save_video", action="store_true",
                        help="Disable video saving")
    parser.add_argument("--video_fps", type=int, default=10)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()

    # Handle negation flags
    if args.no_center_crop:
        args.center_crop = False
    if args.no_save_video:
        args.save_video = False

    return args


# ============================================================
# 2. Model loading (from run_libero_eval_bridge_stage2.py)
# ============================================================

def load_models(args, device):
    """Load InternVL3 + LoRA, LatentActionAligner, and Stage1 MSRQ models."""
    from leap.models.vlms.internvl3 import InternVL3
    from stage2_bridge.models import LatentActionAligner, Stage1MSRQModels

    checkpoint_path = Path(args.bridge_checkpoint)

    # Load config from checkpoint
    config_file = checkpoint_path / "config.json"
    if config_file.exists():
        with open(config_file, 'r') as f:
            saved_config = json.load(f)
        logger.info(f"Loaded config from {config_file}")
    else:
        logger.warning(f"No config.json found at {config_file}, using defaults")
        saved_config = {}

    # Extract config values
    vlm_dim = saved_config.get("vlm_dim", 896)
    code_dim = saved_config.get("code_dim", 32)
    num_heads = saved_config.get("num_heads", 8)
    num_vlm_layers = saved_config.get("num_vlm_layers", 24)
    action_horizon = saved_config.get("action_horizon", 8)
    proprio_dim = saved_config.get("proprio_dim", 8)
    num_patches = saved_config.get("num_patches", 256)
    dropout = saved_config.get("dropout", 0.1)
    num_text_queries = saved_config.get("num_text_queries", 8)
    num_levels = saved_config.get("num_levels", 4)
    num_codes = saved_config.get("num_codes", 256)
    action_dim = saved_config.get("action_dim", 7)

    logger.info(f"Model config: vlm_dim={vlm_dim}, code_dim={code_dim}, "
                f"action_horizon={action_horizon}, num_levels={num_levels}, num_codes={num_codes}")

    # ===== 1. Load InternVL3 =====
    logger.info(f"[1/3] Loading InternVL3 from {args.vlm_model_name}...")
    vlm = InternVL3(
        model_name=args.vlm_model_name,
        device=device,
        dtype=torch.bfloat16,
    )

    # Apply LoRA if found
    lora_dir = checkpoint_path / "vlm_lora"
    if lora_dir.exists() and (lora_dir / "adapter_config.json").exists():
        logger.info(f"  [LoRA] Found LoRA weights at {lora_dir}, applying...")
        try:
            from peft import PeftModel
            vlm.model = PeftModel.from_pretrained(
                vlm.model,
                lora_dir,
                is_trainable=False,
            )
            logger.info("  LoRA applied successfully!")
        except Exception as e:
            logger.warning(f"  Failed to load LoRA: {e}")
    else:
        logger.warning(f"  No LoRA weights found at {lora_dir}")

    vlm.eval()

    # ===== 2. Load Stage1 MSRQ =====
    logger.info(f"[2/3] Loading Stage1 MSRQ from {args.stage1_checkpoint}...")
    stage1_models = Stage1MSRQModels(
        checkpoint_path=args.stage1_checkpoint,
        device=device,
        action_dim=action_dim,
        action_horizon=action_horizon,
        code_dim=code_dim,
        num_codes=num_codes,
        num_levels=num_levels,
    )

    # ===== 3. Load LatentActionAligner =====
    logger.info(f"[3/3] Loading Bridge from {args.bridge_checkpoint}...")
    bridge = LatentActionAligner(
        vlm_dim=vlm_dim,
        code_dim=code_dim,
        action_horizon=action_horizon,
        num_patches=num_patches,
        num_vlm_layers=num_vlm_layers,
        proprio_dim=proprio_dim,
        num_heads=num_heads,
        dropout=dropout,
        num_text_queries=num_text_queries,
        num_levels=num_levels,
        num_codes=num_codes,
    ).to(device)

    # Register frozen MSRQ components for the attention output head
    logger.info("  [AttnHead] Registering frozen MSRQ components...")
    prototypes, temperatures, scales = stage1_models.get_msrq_components()
    bridge.action_head.register_msrq_components(prototypes, temperatures, scales)

    # Load checkpoint weights
    model_file = checkpoint_path / "bridge.pt"
    if not model_file.exists():
        model_file = checkpoint_path / "model.pt"
    if not model_file.exists():
        raise ValueError(f"No model file found in {checkpoint_path}")

    state_dict = torch.load(model_file, map_location=device, weights_only=False)
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    missing, unexpected = bridge.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(f"  Missing keys: {len(missing)}")
    if unexpected:
        logger.warning(f"  Unexpected keys: {len(unexpected)}")

    bridge.eval()

    # Count parameters
    total_params = sum(p.numel() for p in bridge.parameters())
    logger.info(f"  Bridge: {total_params / 1e6:.2f}M parameters")

    return vlm, bridge, stage1_models, saved_config


# ============================================================
# 3. Dataset loading (from test_stage2_checkpoint.py)
# ============================================================

def normalize_image_array(img_array):
    """Normalize image array for PIL.Image.fromarray()."""
    img = np.array(img_array)
    img = np.squeeze(img)

    if img.dtype in [np.float32, np.float64]:
        if img.max() <= 1.0:
            img = img * 255.0
        img = img.astype(np.uint8)

    if img.ndim == 3 and img.shape[0] in [1, 3, 4]:
        img = np.transpose(img, (1, 2, 0))

    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[-1] == 1:
        img = np.concatenate([img, img, img], axis=-1)

    return img


def apply_libero_gripper_transform(actions):
    """Apply LIBERO gripper transform: [-1,1] -> [0,1] (inverted)."""
    actions = actions.copy()
    gripper = actions[..., -1]
    gripper = 1 - np.clip(gripper, 0, 1)
    actions[..., -1] = gripper
    return actions


def normalize_actions(actions, stats, use_q99=True):
    """Normalize actions to [-1, 1] range using dataset statistics."""
    if stats is None:
        return actions

    action_stats = stats["action"]

    if use_q99:
        low = np.array(action_stats["q01"])
        high = np.array(action_stats["q99"])
    else:
        low = np.array(action_stats["min"])
        high = np.array(action_stats["max"])

    mask = action_stats.get("mask", None)

    if mask is not None:
        mask = np.array(mask)
        normalized = actions.copy()
        for dim in range(len(mask)):
            if mask[dim]:
                normalized[..., dim] = np.clip(
                    2 * (actions[..., dim] - low[dim]) / (high[dim] - low[dim] + 1e-8) - 1, -1, 1
                )
        return normalized
    else:
        normalized = np.clip(2 * (actions - low) / (high - low + 1e-8) - 1, -1, 1)
        return normalized


def load_dataset_statistics(data_dir, dataset_name, checkpoint_dir=None):
    """Load dataset statistics for action normalization."""
    import glob as glob_module

    # First try checkpoint directory
    if checkpoint_dir:
        ckpt_stats_path = os.path.join(checkpoint_dir, "dataset_statistics.json")
        if os.path.exists(ckpt_stats_path):
            logger.info(f"Loading dataset statistics from checkpoint: {ckpt_stats_path}")
            with open(ckpt_stats_path, 'r') as f:
                stats = json.load(f)
            if dataset_name in stats:
                stats = stats[dataset_name]
            return stats

    # Fall back to RLDS directory
    stats_pattern = os.path.join(data_dir, dataset_name, "1.0.0", "dataset_statistics_*.json")
    stats_files = glob_module.glob(stats_pattern)

    if not stats_files:
        logger.warning(f"No dataset statistics found at {stats_pattern}")
        return None

    stats_file = stats_files[0]
    logger.info(f"Loading dataset statistics from {stats_file}")
    with open(stats_file, 'r') as f:
        stats = json.load(f)

    if "action" in stats and "mask" not in stats["action"]:
        logger.info("Adding default LIBERO mask: [True]*6 + [False]")
        stats["action"]["mask"] = [True, True, True, True, True, True, False]

    return stats


def load_episodes_per_task(args, num_tasks=10, episodes_per_task=1):
    """Load multiple episodes from each unique task in the dataset."""
    import tensorflow_datasets as tfds

    logger.info(f"Loading {num_tasks} tasks x {episodes_per_task} episodes = "
                f"{num_tasks * episodes_per_task} total from {args.dataset_name}...")

    ds = tfds.load(args.dataset_name, data_dir=args.data_dir, split="train")

    is_libero = 'libero' in args.dataset_name.lower()

    # task_episodes[instruction] = list of episode_data
    task_episodes = {}

    logger.info("Scanning dataset for unique tasks...")
    for episode in ds:
        instruction = None
        for step in episode["steps"]:
            lang = step["language_instruction"]
            if hasattr(lang, 'numpy'):
                instruction = lang.numpy().decode('utf-8')
            else:
                instruction = str(lang)
            break

        if instruction is None:
            continue

        if instruction not in task_episodes:
            task_episodes[instruction] = []

        if len(task_episodes[instruction]) >= episodes_per_task:
            complete_tasks = sum(1 for eps in task_episodes.values()
                                if len(eps) >= episodes_per_task)
            if complete_tasks >= num_tasks:
                break
            continue

        episode_data = {
            "images": [],
            "wrist_images": [],
            "actions": [],
            "proprios": [],
            "instruction": instruction,
        }

        for step in episode["steps"]:
            obs = step["observation"]

            if "image_primary" in obs:
                img = obs["image_primary"].numpy()
            elif "image" in obs:
                img = obs["image"].numpy()
            else:
                img = None
                for key in obs:
                    if "primary" in key.lower() or "image" in key.lower():
                        img = obs[key].numpy()
                        break
            if img is not None:
                episode_data["images"].append(img)

            for key in obs:
                if "wrist" in key.lower():
                    episode_data["wrist_images"].append(obs[key].numpy())
                    break

            action = step["action"].numpy()
            episode_data["actions"].append(action)

            # Try different proprio keys
            proprio = None
            if "proprio" in obs:
                proprio = obs["proprio"].numpy()
            elif "EEF_state" in obs and "gripper_state" in obs:
                eef = obs["EEF_state"].numpy()
                gripper = obs["gripper_state"].numpy()
                proprio = np.concatenate([eef, gripper])

            if proprio is not None:
                episode_data["proprios"].append(proprio)

        episode_data["actions"] = np.array(episode_data["actions"])
        episode_data["proprios"] = (np.array(episode_data["proprios"])
                                    if episode_data["proprios"] else None)
        episode_data["num_steps"] = len(episode_data["actions"])

        if is_libero:
            episode_data["actions"] = apply_libero_gripper_transform(episode_data["actions"])

        episode_data["episode_idx"] = len(task_episodes[instruction])
        task_episodes[instruction].append(episode_data)

    # Flatten to list with task_id and episode_idx
    episodes = []
    task_id = 0
    for instruction, ep_list in task_episodes.items():
        if task_id >= num_tasks:
            break
        for ep_idx, ep_data in enumerate(ep_list[:episodes_per_task]):
            ep_data["task_id"] = task_id
            ep_data["episode_idx"] = ep_idx
            episodes.append(ep_data)
        task_id += 1

    logger.info(f"Found {len(task_episodes)} unique tasks")
    logger.info(f"Loaded {len(episodes)} episodes:")
    for ep in episodes:
        logger.info(f"  Task {ep['task_id']} Ep {ep['episode_idx']}: "
                     f"{ep['num_steps']} steps - '{ep['instruction'][:50]}...'")

    return episodes


# ============================================================
# 4. Inference helpers (from run_libero_eval_bridge_stage2.py)
# ============================================================

def center_crop_and_resize(img_pil, resize_size=224, crop_scale=0.9):
    """Center crop image by crop_scale, then resize. Matches training RandomResizedCrop."""
    w, h = img_pil.size
    crop_w, crop_h = int(w * crop_scale), int(h * crop_scale)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    img_pil = img_pil.crop((left, top, left + crop_w, top + crop_h))
    return img_pil.resize((resize_size, resize_size), Image.BILINEAR)


def normalize_proprio(proprio, stats):
    """Normalize proprio to [-1, 1] using q01/q99 (same as RLDS training)."""
    if stats is None:
        return proprio
    proprio_stats = stats.get("proprio", None)
    if proprio_stats is None:
        return proprio
    low = np.array(proprio_stats["q01"])
    high = np.array(proprio_stats["q99"])
    normalized = np.clip(2 * (proprio - low) / (high - low + 1e-8) - 1, -1, 1)
    return normalized


def run_bridge_inference(vlm, bridge, stage1_models, images, instruction, proprio,
                         device, stats=None, center_crop=True):
    """
    Run Bridge inference and return predicted actions + z_q_pred.

    Args:
        vlm: InternVL3 model (with optional LoRA)
        bridge: LatentActionAligner
        stage1_models: Stage1MSRQModels
        images: List of PIL Images [primary, wrist]
        instruction: Task instruction string
        proprio: Proprio state array (proprio_dim,)
        device: torch device
        stats: Dataset statistics for proprio normalization
        center_crop: Whether to center crop images

    Returns:
        actions_pred: (action_horizon, action_dim) numpy - normalized [-1,1]
        z_q_pred: (action_horizon, code_dim) numpy
        aux_info: dict with auxiliary information from Bridge
    """
    with torch.no_grad():
        # 1. Optionally center crop
        if center_crop:
            images = [center_crop_and_resize(img, 224, 0.9) for img in images]

        # 2. VLM forward: extract all layers
        hidden_states, token_info = vlm.extract_all_layers(images, instruction)

        # 3. Extract image and text features
        image_mask = token_info['image_mask'][0]
        text_mask = token_info['text_mask'][0]
        C_R = hidden_states[:, :, image_mask, :].float()
        C_text = hidden_states[:, :, text_mask, :].float()

        # 4. Prepare proprio
        if proprio is not None:
            proprio_normalized = normalize_proprio(proprio, stats)
            proprio_tensor = torch.tensor(
                proprio_normalized, dtype=torch.float32
            ).unsqueeze(0).to(device)
        else:
            proprio_tensor = torch.zeros(1, 8, dtype=torch.float32, device=device)

        # 5. Bridge forward
        z_q_pred, aux_info = bridge(C_R, proprio_tensor, multi_layer_text=C_text)

        # 6. Decode to actions
        actions_pred = stage1_models.decode(z_q_pred)  # (1, T, action_dim)

    actions_np = actions_pred.cpu().numpy()[0]  # (T, action_dim)
    z_q_np = z_q_pred.cpu().numpy()[0]  # (T, code_dim)

    return actions_np, z_q_np, aux_info


# ============================================================
# 5. GT encode (Stage1 encode GT actions -> z_gt for comparison)
# ============================================================

def encode_gt_actions(stage1_models, actions_gt, device):
    """
    Encode GT actions to latent codes using Stage1 encoder.

    Args:
        stage1_models: Stage1MSRQModels
        actions_gt: (T, action_dim) numpy - normalized [-1,1]
        device: torch device

    Returns:
        z_gt: (T, code_dim) numpy
    """
    actions_tensor = torch.tensor(
        actions_gt, dtype=torch.float32
    ).unsqueeze(0).to(device)  # (1, T, action_dim)

    z_gt = stage1_models.encode(actions_tensor)  # (1, T, code_dim)
    return z_gt.cpu().numpy()[0]  # (T, code_dim)


# ============================================================
# 6. Single episode test with action chunking
# ============================================================

def test_episode_continuous(vlm, bridge, stage1_models, episode_data, dataset_stats,
                            device, center_crop=True, action_horizon=8):
    """
    Test Bridge on a single episode using Action Chunking.

    Every `action_horizon` steps, run inference once and use ALL predicted actions.

    Returns:
        gt_actions: (num_steps, action_dim) normalized GT
        predicted_actions: (num_steps, action_dim) predicted
        z_q_metrics: dict with z_q_pred vs z_gt comparison data
    """
    num_steps = episode_data["num_steps"]
    action_dim = episode_data["actions"].shape[1]

    # Normalize GT actions
    gt_actions_normalized = normalize_actions(episode_data["actions"], dataset_stats)

    # Storage
    predicted_actions = np.zeros((num_steps, action_dim))
    all_z_q_pred = []
    all_z_gt = []

    # Inference every action_horizon steps
    for chunk_start in range(0, num_steps, action_horizon):
        try:
            # Prepare images
            img_primary = Image.fromarray(
                normalize_image_array(episode_data["images"][chunk_start])
            )
            images = [img_primary]

            if (episode_data["wrist_images"]
                    and len(episode_data["wrist_images"]) > chunk_start):
                img_wrist = Image.fromarray(
                    normalize_image_array(episode_data["wrist_images"][chunk_start])
                )
                images.append(img_wrist)

            # Proprio
            proprio = None
            if (episode_data["proprios"] is not None
                    and len(episode_data["proprios"]) > chunk_start):
                proprio = episode_data["proprios"][chunk_start]

            # Run inference
            pred_actions, z_q_pred, _ = run_bridge_inference(
                vlm, bridge, stage1_models,
                images, episode_data["instruction"], proprio,
                device, stats=dataset_stats, center_crop=center_crop,
            )

            # Fill predicted actions for this chunk
            chunk_end = min(chunk_start + action_horizon, num_steps)
            actions_to_use = chunk_end - chunk_start
            predicted_actions[chunk_start:chunk_end] = pred_actions[:actions_to_use]

            # Collect z_q_pred and z_gt
            all_z_q_pred.append(z_q_pred[:actions_to_use])

            gt_chunk = gt_actions_normalized[chunk_start:chunk_end]
            if len(gt_chunk) == action_horizon:
                z_gt = encode_gt_actions(stage1_models, gt_chunk, device)
                all_z_gt.append(z_gt)
            else:
                gt_padded = np.zeros((action_horizon, action_dim))
                gt_padded[:len(gt_chunk)] = gt_chunk
                z_gt = encode_gt_actions(stage1_models, gt_padded, device)
                all_z_gt.append(z_gt[:len(gt_chunk)])

        except Exception as e:
            logger.warning(f"  Chunk {chunk_start}: Inference failed - {e}")
            import traceback
            traceback.print_exc()
            if chunk_start > 0:
                predicted_actions[chunk_start:min(chunk_start + action_horizon, num_steps)] = \
                    predicted_actions[chunk_start - 1]

    # Compute z_q metrics
    z_q_metrics = {}
    if all_z_q_pred and all_z_gt:
        z_q_pred_all = np.concatenate(all_z_q_pred, axis=0)
        z_gt_all = np.concatenate(all_z_gt, axis=0)
        min_len = min(len(z_q_pred_all), len(z_gt_all))
        z_q_pred_all = z_q_pred_all[:min_len]
        z_gt_all = z_gt_all[:min_len]

        # MSE
        z_q_mse = np.mean((z_q_pred_all - z_gt_all) ** 2)

        # Cosine similarity per timestep
        dot = np.sum(z_q_pred_all * z_gt_all, axis=-1)
        norm_pred = np.linalg.norm(z_q_pred_all, axis=-1) + 1e-8
        norm_gt = np.linalg.norm(z_gt_all, axis=-1) + 1e-8
        cosine_sim = dot / (norm_pred * norm_gt)

        z_q_metrics = {
            "z_q_mse": float(z_q_mse),
            "z_q_cosine_mean": float(np.mean(cosine_sim)),
            "z_q_cosine_std": float(np.std(cosine_sim)),
            "z_q_pred_norm_mean": float(np.mean(norm_pred)),
            "z_gt_norm_mean": float(np.mean(norm_gt)),
            "z_q_pred_all": z_q_pred_all,
            "z_gt_all": z_gt_all,
        }

    return gt_actions_normalized, predicted_actions, z_q_metrics


# ============================================================
# 7. Visualization (from test_stage2_checkpoint.py)
# ============================================================

def plot_continuous_episode_with_task(episode_actions, predicted, task_id, episode_idx,
                                     instruction, output_dir):
    """Plot GT vs Predicted action curves for a single episode."""
    os.makedirs(output_dir, exist_ok=True)

    num_steps = len(episode_actions)
    time_steps = np.arange(num_steps)

    dim_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']
    num_dims = episode_actions.shape[1]

    errors = np.abs(episode_actions - predicted)
    mse = np.mean((episode_actions - predicted) ** 2)
    mae = np.mean(errors)
    per_dim_mae = np.mean(errors, axis=0)

    fig, axes = plt.subplots(num_dims + 1, 1, figsize=(16, 14))

    for dim in range(num_dims):
        ax = axes[dim]
        name = dim_names[dim] if dim < len(dim_names) else f'dim_{dim}'

        ax.plot(time_steps, episode_actions[:, dim], 'b-', label='GT',
                linewidth=1.5, alpha=0.8)
        ax.plot(time_steps, predicted[:, dim], 'r--', label='Pred',
                linewidth=1.5, alpha=0.8)
        ax.fill_between(time_steps, episode_actions[:, dim], predicted[:, dim],
                         alpha=0.2, color='red')

        dim_mae = per_dim_mae[dim]
        ax.set_ylabel(f'{name}\n(MAE:{dim_mae:.4f})', fontsize=9)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    # L2 error
    ax_err = axes[-1]
    total_error = np.sqrt(np.sum(errors**2, axis=1))
    ax_err.plot(time_steps, total_error, 'purple', linewidth=1.5, label='L2 Error')
    ax_err.fill_between(time_steps, 0, total_error, alpha=0.3, color='purple')
    ax_err.set_ylabel('L2 Error', fontsize=9)
    ax_err.set_xlabel('Time Step', fontsize=10)
    ax_err.legend(loc='upper right', fontsize=8)
    ax_err.grid(True, alpha=0.3)

    # Region highlighting
    region_size = num_steps // 3
    for ax in axes:
        ax.axvspan(0, region_size, alpha=0.08, color='blue')
        ax.axvspan(region_size, 2 * region_size, alpha=0.08, color='green')
        ax.axvspan(2 * region_size, num_steps, alpha=0.08, color='orange')

    fig.suptitle(
        f'Bridge Stage 2 | Task {task_id} Episode {episode_idx}: {instruction[:70]}...\n'
        f'Steps: {num_steps} | MSE: {mse:.6f} | MAE: {mae:.6f}',
        fontsize=10,
    )
    plt.tight_layout()

    output_path = os.path.join(output_dir,
                               f"task_{task_id:02d}_ep_{episode_idx:02d}_trajectory.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"  Saved: {output_path}")

    # Regional statistics
    region_size = max(1, num_steps // 3)
    begin_err = np.mean(errors[:region_size])
    middle_err = (np.mean(errors[region_size:2 * region_size])
                  if num_steps > region_size else begin_err)
    end_err = (np.mean(errors[2 * region_size:])
               if num_steps > 2 * region_size else middle_err)

    logger.info(f"  Regional MAE - Begin: {begin_err:.4f}, "
                f"Middle: {middle_err:.4f}, End: {end_err:.4f}")
    logger.info(f"  Per-dim MAE - x:{per_dim_mae[0]:.4f} y:{per_dim_mae[1]:.4f} "
                f"z:{per_dim_mae[2]:.4f} roll:{per_dim_mae[3]:.4f} "
                f"pitch:{per_dim_mae[4]:.4f} yaw:{per_dim_mae[5]:.4f} "
                f"grip:{per_dim_mae[6]:.4f}")

    return {
        "mse": float(mse),
        "mae": float(mae),
        "begin_mae": float(begin_err),
        "middle_mae": float(middle_err),
        "end_mae": float(end_err),
        "per_dim_mae": per_dim_mae.tolist(),
    }


def save_episode_video(episode_data, gt_actions, predicted_actions, task_id,
                       episode_idx, instruction, output_dir, fps=10):
    """Save episode video with GT vs Predicted actions overlaid."""
    os.makedirs(output_dir, exist_ok=True)

    images = episode_data["images"]
    num_steps = len(images)

    if num_steps == 0:
        logger.warning(f"No images for Task {task_id} Ep {episode_idx}")
        return

    first_img = normalize_image_array(images[0])
    h, w = first_img.shape[:2]

    output_path = os.path.join(output_dir,
                               f"task_{task_id:02d}_ep_{episode_idx:02d}_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    dim_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'grip']

    for step_idx in range(num_steps):
        img = normalize_image_array(images[step_idx])

        if img.shape[-1] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        thickness = 1

        cv2.putText(img,
                    f"Task {task_id} Ep {episode_idx} | Step {step_idx}/{num_steps}",
                    (10, 20), font, font_scale, (255, 255, 255), thickness)
        cv2.putText(img, instruction[:50] + "...",
                    (10, 40), font, font_scale * 0.8, (200, 200, 200), thickness)

        if step_idx < len(gt_actions) and step_idx < len(predicted_actions):
            gt = gt_actions[step_idx]
            pred = predicted_actions[step_idx]
            error = np.abs(gt - pred)

            y_start = h - 80

            cv2.putText(img, "GT:", (10, y_start), font, font_scale,
                        (0, 255, 0), thickness)
            cv2.putText(img, "Pred:", (10, y_start + 18), font, font_scale,
                        (0, 0, 255), thickness)
            cv2.putText(img, "Err:", (10, y_start + 36), font, font_scale,
                        (255, 255, 0), thickness)

            for i, name in enumerate(dim_names[:min(len(gt), 7)]):
                x_pos = 50 + i * 32
                cv2.putText(img, f"{gt[i]:.2f}", (x_pos, y_start),
                            font, font_scale * 0.8, (0, 255, 0), thickness)
                cv2.putText(img, f"{pred[i]:.2f}", (x_pos, y_start + 18),
                            font, font_scale * 0.8, (0, 0, 255), thickness)
                err_color = ((0, 255, 255) if error[i] < 0.1
                             else (0, 165, 255) if error[i] < 0.2
                             else (0, 0, 255))
                cv2.putText(img, f"{error[i]:.2f}", (x_pos, y_start + 36),
                            font, font_scale * 0.8, err_color, thickness)

            step_mae = np.mean(error)
            cv2.putText(img, f"MAE: {step_mae:.4f}", (10, y_start + 54),
                        font, font_scale, (255, 255, 255), thickness)

        video_writer.write(img)

    video_writer.release()
    logger.info(f"  Saved video: {output_path}")


def plot_error_summary(all_results, output_dir):
    """Plot summary of errors across all tasks/episodes."""
    os.makedirs(output_dir, exist_ok=True)

    dim_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']
    num_episodes = len(all_results)

    per_dim_maes = np.array([r["per_dim_mae"] for r in all_results])
    episode_maes = np.array([r["mae"] for r in all_results])

    task_ids = [r.get("task_id", i) for i, r in enumerate(all_results)]
    unique_tasks = sorted(set(task_ids))
    episodes_per_task = (num_episodes // len(unique_tasks)
                         if len(unique_tasks) > 0 else 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f'Bridge Stage 2 Prediction Error Summary ({num_episodes} Episodes)',
        fontsize=12,
    )

    ax1 = axes[0]

    if episodes_per_task > 1:
        task_means = []
        task_stds = []
        for tid in unique_tasks:
            task_maes = [r["mae"] for r in all_results if r.get("task_id") == tid]
            task_means.append(np.mean(task_maes))
            task_stds.append(np.std(task_maes))

        x_pos = np.arange(len(unique_tasks))
        bars = ax1.bar(x_pos, task_means, yerr=task_stds, capsize=4,
                       alpha=0.7, color='steelblue')
        ax1.set_xlabel('Task ID')
        ax1.set_ylabel('Mean Absolute Error')
        ax1.set_title(f'MAE per Task (mean +/- std over {episodes_per_task} eps)')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(unique_tasks)
        ax1.grid(True, alpha=0.3, axis='y')

        for bar, val in zip(bars, task_means):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    else:
        bars = ax1.bar(range(num_episodes), episode_maes,
                       alpha=0.7, color='steelblue')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Mean Absolute Error')
        ax1.set_title('MAE per Episode')
        ax1.set_xticks(range(num_episodes))
        ax1.grid(True, alpha=0.3, axis='y')

        for bar, val in zip(bars, episode_maes):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    ax2 = axes[1]
    mean_per_dim = np.mean(per_dim_maes, axis=0)
    std_per_dim = np.std(per_dim_maes, axis=0)
    x_pos = np.arange(len(dim_names))
    bars2 = ax2.bar(x_pos, mean_per_dim, yerr=std_per_dim, capsize=5,
                    alpha=0.7, color='coral')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(dim_names)
    ax2.set_ylabel('Mean Absolute Error')
    ax2.set_title(f'MAE per Dimension (avg over {num_episodes} episodes)')
    ax2.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars2, mean_per_dim):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    output_path = os.path.join(output_dir, "error_summary.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Saved: {output_path}")


# ============================================================
# 8. z_q diagnostics (new)
# ============================================================

def diagnose_bridge_zq(all_z_q_metrics, output_dir):
    """
    Analyze z_q_pred vs z_gt across all episodes.

    Produces:
    - Per-episode MSE and cosine similarity summary
    - Scatter plot of z_q_pred vs z_gt (first 2 dims)
    - Histogram of cosine similarities
    - Per-dimension MSE bar chart
    - Per-episode cosine box plot
    """
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("Z_Q DIAGNOSTICS: Bridge z_q_pred vs Stage1 z_gt")
    print("=" * 60)

    valid_metrics = [m for m in all_z_q_metrics if m]
    if not valid_metrics:
        print("  No z_q metrics collected (all chunks failed?)")
        return None

    # Summary statistics
    mse_values = [m["z_q_mse"] for m in valid_metrics]
    cos_values = [m["z_q_cosine_mean"] for m in valid_metrics]
    pred_norms = [m["z_q_pred_norm_mean"] for m in valid_metrics]
    gt_norms = [m["z_gt_norm_mean"] for m in valid_metrics]

    print(f"\n  Episodes analyzed: {len(valid_metrics)}")
    print(f"  z_q MSE:        {np.mean(mse_values):.6f} +/- {np.std(mse_values):.6f}")
    print(f"  z_q Cosine Sim: {np.mean(cos_values):.4f} +/- {np.std(cos_values):.4f}")
    print(f"  z_q_pred ||:    {np.mean(pred_norms):.4f}")
    print(f"  z_gt ||:        {np.mean(gt_norms):.4f}")

    # Collect all z_q vectors for scatter/histogram
    all_z_pred = []
    all_z_gt = []
    for m in valid_metrics:
        if "z_q_pred_all" in m and "z_gt_all" in m:
            all_z_pred.append(m["z_q_pred_all"])
            all_z_gt.append(m["z_gt_all"])

    if not all_z_pred:
        print("  No raw z_q data for visualization.")
        return None

    z_pred_cat = np.concatenate(all_z_pred, axis=0)  # (N, code_dim)
    z_gt_cat = np.concatenate(all_z_gt, axis=0)

    # Compute per-sample cosine similarity
    dot = np.sum(z_pred_cat * z_gt_cat, axis=-1)
    norm_p = np.linalg.norm(z_pred_cat, axis=-1) + 1e-8
    norm_g = np.linalg.norm(z_gt_cat, axis=-1) + 1e-8
    all_cosines = dot / (norm_p * norm_g)

    # Per-dimension MSE
    per_dim_mse = np.mean((z_pred_cat - z_gt_cat) ** 2, axis=0)

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Bridge z_q Diagnostics: z_q_pred vs z_gt", fontsize=13)

    # 1. Scatter: z_q_pred vs z_gt (first 2 dims)
    ax = axes[0, 0]
    ax.scatter(z_gt_cat[:, 0], z_pred_cat[:, 0], alpha=0.3, s=10, label='dim 0')
    if z_gt_cat.shape[1] > 1:
        ax.scatter(z_gt_cat[:, 1], z_pred_cat[:, 1], alpha=0.3, s=10, label='dim 1')
    lim = max(abs(z_gt_cat[:, :2]).max(), abs(z_pred_cat[:, :2]).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], 'k--', alpha=0.3, label='y=x')
    ax.set_xlabel('z_gt')
    ax.set_ylabel('z_q_pred')
    ax.set_title('z_q scatter (dims 0,1)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Cosine similarity histogram
    ax = axes[0, 1]
    ax.hist(all_cosines, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax.axvline(np.mean(all_cosines), color='red', linestyle='--',
               label=f'mean={np.mean(all_cosines):.4f}')
    ax.set_xlabel('Cosine Similarity')
    ax.set_ylabel('Count')
    ax.set_title('Cosine Similarity Distribution')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 3. Per-dimension MSE bar chart
    ax = axes[1, 0]
    code_dim = len(per_dim_mse)
    ax.bar(range(code_dim), per_dim_mse, alpha=0.7, color='coral')
    ax.set_xlabel('Code Dimension')
    ax.set_ylabel('MSE')
    ax.set_title(f'Per-Dimension MSE (code_dim={code_dim})')
    ax.grid(True, alpha=0.3, axis='y')

    # 4. Per-episode cosine box plot
    ax = axes[1, 1]
    episode_cosines = []
    for m in valid_metrics:
        if "z_q_pred_all" in m and "z_gt_all" in m:
            zp = m["z_q_pred_all"]
            zg = m["z_gt_all"]
            d = np.sum(zp * zg, axis=-1)
            np_ = np.linalg.norm(zp, axis=-1) + 1e-8
            ng = np.linalg.norm(zg, axis=-1) + 1e-8
            episode_cosines.append(d / (np_ * ng))

    if episode_cosines:
        ax.boxplot(episode_cosines, showfliers=False)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Cosine Similarity')
        ax.set_title('Per-Episode Cosine Distribution')
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    output_path = os.path.join(output_dir, "zq_analysis.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"Saved: {output_path}")

    # Quality assessment
    mean_cos = np.mean(cos_values)
    print(f"\n  Quality Assessment:")
    if mean_cos > 0.9:
        print(f"    Cosine > 0.9: Excellent z_q alignment")
    elif mean_cos > 0.7:
        print(f"    Cosine > 0.7: Good z_q alignment")
    elif mean_cos > 0.5:
        print(f"    Cosine > 0.5: Moderate z_q alignment - may need more training")
    else:
        print(f"    Cosine <= 0.5: Poor z_q alignment - check training")

    return {
        "z_q_mse_mean": float(np.mean(mse_values)),
        "z_q_mse_std": float(np.std(mse_values)),
        "z_q_cosine_mean": float(np.mean(cos_values)),
        "z_q_cosine_std": float(np.std(cos_values)),
        "z_q_pred_norm_mean": float(np.mean(pred_norms)),
        "z_gt_norm_mean": float(np.mean(gt_norms)),
    }


# ============================================================
# 9. Main
# ============================================================

def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device)

    # Load models
    logger.info("Loading models...")
    vlm, bridge, stage1_models, saved_config = load_models(args, device)

    action_horizon = saved_config.get("action_horizon", 8)

    # Load dataset statistics
    checkpoint_dir = str(Path(args.bridge_checkpoint))
    dataset_stats = load_dataset_statistics(
        args.data_dir, args.dataset_name, checkpoint_dir=checkpoint_dir
    )

    if dataset_stats is not None:
        logger.info("Action stats loaded:")
        logger.info(f"  q01: {dataset_stats['action']['q01']}")
        logger.info(f"  q99: {dataset_stats['action']['q99']}")
        if "mask" in dataset_stats["action"]:
            logger.info(f"  mask: {dataset_stats['action']['mask']}")
    else:
        logger.warning("No dataset statistics found - actions will NOT be normalized!")

    # Load episodes
    episodes = load_episodes_per_task(
        args, num_tasks=args.num_tasks, episodes_per_task=args.episodes_per_task
    )

    # Test each episode
    print("\n" + "=" * 60)
    print(f"Testing {args.num_tasks} Tasks x {args.episodes_per_task} Episodes "
          f"= {len(episodes)} Total")
    print("=" * 60)

    all_results = []
    all_z_q_metrics = []

    for episode_data in tqdm(episodes, desc="Processing episodes"):
        task_id = episode_data["task_id"]
        episode_idx = episode_data.get("episode_idx", 0)
        logger.info(f"\nTask {task_id} Episode {episode_idx}: "
                     f"{episode_data['instruction'][:50]}...")

        # Run inference with action chunking
        gt_actions, predicted_actions, z_q_metrics = test_episode_continuous(
            vlm, bridge, stage1_models, episode_data, dataset_stats,
            device, center_crop=args.center_crop, action_horizon=action_horizon,
        )

        # Plot trajectory
        results = plot_continuous_episode_with_task(
            gt_actions, predicted_actions,
            task_id, episode_idx, episode_data["instruction"], args.output_dir,
        )
        results["task_id"] = task_id
        results["episode_idx"] = episode_idx
        all_results.append(results)
        all_z_q_metrics.append(z_q_metrics)

        # Save video
        if args.save_video:
            save_episode_video(
                episode_data, gt_actions, predicted_actions,
                task_id, episode_idx, episode_data["instruction"],
                args.output_dir, fps=args.video_fps,
            )

    # Error summary plot
    if all_results:
        plot_error_summary(all_results, args.output_dir)

    # z_q diagnostics
    zq_summary = diagnose_bridge_zq(all_z_q_metrics, args.output_dir)

    # Regional error summary
    print("\n" + "=" * 60)
    print(f"Multi-Task Regional Analysis ({len(episodes)} Episodes)")
    print("=" * 60)

    if all_results:
        avg_begin = np.mean([r["begin_mae"] for r in all_results])
        avg_middle = np.mean([r["middle_mae"] for r in all_results])
        avg_end = np.mean([r["end_mae"] for r in all_results])

        print(f"Average MAE by region:")
        print(f"  Beginning (0-33%):  {avg_begin:.4f}")
        print(f"  Middle (33-66%):    {avg_middle:.4f}")
        print(f"  End (66-100%):      {avg_end:.4f}")

        # Per-task summary
        if args.episodes_per_task > 1:
            print(f"\nPer-Task Aggregated MAE (mean +/- std):")
            task_results = {}
            for res, ep in zip(all_results, episodes):
                tid = res["task_id"]
                if tid not in task_results:
                    task_results[tid] = {"maes": [], "instruction": ep["instruction"]}
                task_results[tid]["maes"].append(res["mae"])

            for tid in sorted(task_results.keys()):
                maes = task_results[tid]["maes"]
                instr = task_results[tid]["instruction"]
                mean_mae = np.mean(maes)
                std_mae = np.std(maes)
                print(f"  Task {tid}: MAE={mean_mae:.4f} +/- {std_mae:.4f} | "
                      f"{instr[:45]}...")
        else:
            print(f"\nPer-Episode MAE:")
            for res, ep in zip(all_results, episodes):
                task_id = res.get("task_id", 0)
                ep_idx = res.get("episode_idx", 0)
                print(f"  Task {task_id} Ep {ep_idx}: MAE={res['mae']:.4f} | "
                      f"{ep['instruction'][:45]}...")

    # Overall summary
    print("\n" + "=" * 60)
    print("Bridge Stage 2 Test Summary")
    print("=" * 60)

    if all_results:
        avg_mae = np.mean([r["mae"] for r in all_results])
        std_mae = np.std([r["mae"] for r in all_results])
        avg_mse = np.mean([r["mse"] for r in all_results])
        avg_per_dim = np.mean([r["per_dim_mae"] for r in all_results], axis=0)

        print(f"Tested {len(all_results)} episodes")
        print(f"Action MSE: {avg_mse:.6f}")
        print(f"Action MAE: {avg_mae:.6f} +/- {std_mae:.6f}")

        dim_names = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper']
        print(f"\nPer-dimension Average MAE:")
        for name, val in zip(dim_names, avg_per_dim):
            print(f"  {name}: {val:.4f}")

        if zq_summary:
            print(f"\nz_q Analysis:")
            print(f"  MSE:        {zq_summary['z_q_mse_mean']:.6f}")
            print(f"  Cosine Sim: {zq_summary['z_q_cosine_mean']:.4f}")

        # Quality assessment
        print("\n" + "=" * 60)
        print("Quality Assessment")
        print("=" * 60)

        if avg_mse < 0.01:
            print("  Action MSE < 0.01: Excellent!")
        elif avg_mse < 0.05:
            print("  Action MSE < 0.05: Good")
        elif avg_mse < 0.1:
            print("  Action MSE < 0.1: Acceptable, but could be better")
        else:
            print("  Action MSE >= 0.1: Poor - consider more training")

    # Save results.json
    results_json = {
        "args": {
            "bridge_checkpoint": args.bridge_checkpoint,
            "stage1_checkpoint": args.stage1_checkpoint,
            "vlm_model_name": args.vlm_model_name,
            "dataset_name": args.dataset_name,
            "num_tasks": args.num_tasks,
            "episodes_per_task": args.episodes_per_task,
            "center_crop": args.center_crop,
        },
        "episodes": [],
        "summary": {},
    }

    for res, ep in zip(all_results, episodes):
        results_json["episodes"].append({
            "task_id": res["task_id"],
            "episode_idx": res["episode_idx"],
            "instruction": ep["instruction"],
            "mse": res["mse"],
            "mae": res["mae"],
            "begin_mae": res["begin_mae"],
            "middle_mae": res["middle_mae"],
            "end_mae": res["end_mae"],
            "per_dim_mae": res["per_dim_mae"],
        })

    if all_results:
        results_json["summary"] = {
            "avg_mse": float(avg_mse),
            "avg_mae": float(avg_mae),
            "std_mae": float(std_mae),
            "avg_per_dim_mae": avg_per_dim.tolist(),
            "avg_begin_mae": float(avg_begin),
            "avg_middle_mae": float(avg_middle),
            "avg_end_mae": float(avg_end),
        }

    if zq_summary:
        results_json["zq_analysis"] = zq_summary

    results_path = os.path.join(args.output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    logger.info(f"\nSaved results to: {results_path}")

    print(f"\nAll outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

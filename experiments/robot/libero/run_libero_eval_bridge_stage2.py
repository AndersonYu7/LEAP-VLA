"""
run_libero_eval_bridge_stage2.py

Evaluates a trained Stage 2 Bridge policy in LIBERO simulation benchmark.

Pipeline:
    1. InternVL3 + LoRA → multi_layer_hidden_states
    2. LatentActionAligner → z_q_pred
    3. Stage1 MSRQ Decoder → actions
"""

import json
import logging
import os
import sys
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Union

import draccus
import numpy as np
import torch
import tqdm
from libero.libero import benchmark
from PIL import Image

import wandb

# Append paths
sys.path.append("../..")
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_wrist_image,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.robot_utils import (
    DATE_TIME,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)


# Define task suite constants
class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


# Define max steps for each task suite
TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL: 520,
    TaskSuite.LIBERO_OBJECT: 520,
    TaskSuite.LIBERO_GOAL: 520,
    TaskSuite.LIBERO_10: 520,
    TaskSuite.LIBERO_90: 520,
}


# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


@dataclass
class BridgeStage2EvalConfig:
    """Configuration for Stage 2 Bridge LIBERO evaluation."""
    # fmt: off

    # ===== Model Paths =====
    bridge_checkpoint: Union[str, Path] = ""        # Stage 2 checkpoint directory
    stage1_checkpoint: Union[str, Path] = ""        # Stage 1 MSRQ checkpoint
    vlm_type: str = "internvl3"                     # VLM backbone: 'internvl3'
    vlm_model_name: str = "OpenGVLab/InternVL3-1B-hf"

    # ===== Architecture (loaded from config.json) =====
    action_dim: int = 7
    action_horizon: int = 8
    proprio_dim: int = 8
    num_codes: int = 256
    code_dim: int = 32
    num_rvq_levels: int = 4

    # ===== LIBERO Environment =====
    task_suite_name: str = TaskSuite.LIBERO_SPATIAL
    num_trials_per_task: int = 50
    task_id: Optional[int] = None          # Run only this task (0-indexed). None = all tasks
    num_steps_wait: int = 10
    env_img_res: int = 256
    initial_states_path: str = "DEFAULT"

    # ===== Inference =====
    num_open_loop_steps: int = 8      # Action chunking (model predicts 8 steps)
    exec_horizon: int = 8             # Actually execute this many steps before re-query (default=8, try 4 for more frequent re-query)
    num_images_in_input: int = 2      # Primary + wrist
    center_crop: bool = False         # Center crop images (keep False: all reported results use no crop)
    blank_instruction: bool = False   # Use empty string as instruction (language ablation test)

    # ===== Logging =====
    run_id_note: Optional[str] = None
    local_log_dir: str = "./experiments/logs"
    use_wandb: bool = False
    wandb_entity: str = "your-wandb-entity"
    wandb_project: str = "bridge-stage2-eval"

    seed: int = 7
    save_version: str = "bridge-stage2"

    # fmt: on


def log_message(message: str, log_file=None):
    """Log a message to console and optionally to a log file."""
    logger.info(message)
    if log_file:
        log_file.write(message + "\n")
        log_file.flush()


def set_robot_constants():
    """Set robot constants for LIBERO."""
    import leap.vla.constants as vla_constants
    vla_constants.ROBOT_PLATFORM = "LIBERO"
    vla_constants.NUM_ACTIONS_CHUNK = 8
    vla_constants.ACTION_DIM = 7
    vla_constants.PROPRIO_DIM = 8


def load_models(cfg: BridgeStage2EvalConfig, device: torch.device):
    """Load InternVL3 + LoRA, LatentActionAligner, and Stage1 MSRQ models."""
    from leap.models.vlms.internvl3 import InternVL3
    from stage2_bridge.models import LatentActionAligner, Stage1MSRQModels

    checkpoint_path = Path(cfg.bridge_checkpoint)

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
    code_dim = saved_config.get("code_dim", cfg.code_dim)
    num_heads = saved_config.get("num_heads", 8)
    num_vlm_layers = saved_config.get("num_vlm_layers", 24)
    action_horizon = saved_config.get("action_horizon", cfg.action_horizon)
    proprio_dim = saved_config.get("proprio_dim", cfg.proprio_dim)
    num_patches = saved_config.get("num_patches", 256)
    dropout = saved_config.get("dropout", 0.1)
    num_text_queries = saved_config.get("num_text_queries", 8)
    num_levels = saved_config.get("num_levels", cfg.num_rvq_levels)
    num_codes = saved_config.get("num_codes", cfg.num_codes)
    vlm_type = saved_config.get("vlm_type", cfg.vlm_type)
    vlm_model_name = saved_config.get("vlm_model_name", cfg.vlm_model_name)

    logger.info(f"Model config: vlm_type={vlm_type}, vlm_dim={vlm_dim}, code_dim={code_dim}, "
                f"num_levels={num_levels}, num_codes={num_codes}")

    # ===== 1. Load VLM =====
    attn_implementation = saved_config.get("attn_implementation", None)
    logger.info(f"[1/3] Loading InternVL3 from {vlm_model_name}...")
    vlm = InternVL3(
        model_name=vlm_model_name,
        device=device,
        dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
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
    logger.info(f"[2/3] Loading Stage1 MSRQ from {cfg.stage1_checkpoint}...")
    stage1_models = Stage1MSRQModels(
        checkpoint_path=cfg.stage1_checkpoint,
        device=device,
        action_dim=cfg.action_dim,
        action_horizon=action_horizon,
        code_dim=code_dim,
        num_codes=num_codes,
        num_levels=num_levels,
    )

    # ===== 3. Load LatentActionAligner =====
    logger.info(f"[3/3] Loading Bridge from {cfg.bridge_checkpoint}...")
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


def load_dataset_statistics(checkpoint_path: Path, task_suite_name: str):
    """Load dataset statistics for action denormalization."""
    # Try checkpoint directory first
    stats_file = checkpoint_path / "dataset_statistics.json"
    if stats_file.exists():
        with open(stats_file, 'r') as f:
            stats = json.load(f)

        # Check for task-specific stats
        # Try with _no_noops suffix first (common for LIBERO)
        key = f"{task_suite_name}_no_noops"
        if key in stats:
            logger.info(f"Using dataset stats key: {key}")
            return stats[key]
        elif task_suite_name in stats:
            logger.info(f"Using dataset stats key: {task_suite_name}")
            return stats[task_suite_name]
        else:
            # Return first available stats
            logger.warning(f"Task suite {task_suite_name} not found in stats, using first available")
            return list(stats.values())[0] if stats else None

    logger.warning(f"No dataset_statistics.json found at {checkpoint_path}")
    return None


def denormalize_actions(actions: np.ndarray, stats: dict) -> np.ndarray:
    """Denormalize actions from [-1, 1] to original range."""
    if stats is None:
        return actions

    action_stats = stats.get("action", stats)

    # Use q01/q99 for denormalization (same as normalization)
    low = np.array(action_stats.get("q01", action_stats.get("min", [-1]*7)))
    high = np.array(action_stats.get("q99", action_stats.get("max", [1]*7)))
    mask = action_stats.get("mask", [True]*6 + [False])

    denorm = actions.copy()
    for dim in range(len(mask)):
        if mask[dim]:
            # Inverse of: normalized = 2 * (x - low) / (high - low) - 1
            # x = (normalized + 1) / 2 * (high - low) + low
            denorm[..., dim] = (actions[..., dim] + 1) / 2 * (high[dim] - low[dim]) + low[dim]

    return denorm


def normalize_proprio(proprio: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize proprio to [-1, 1] using BOUNDS_Q99 (same as RLDS training)."""
    if stats is None:
        return proprio
    proprio_stats = stats.get("proprio", None)
    if proprio_stats is None:
        return proprio
    low = np.array(proprio_stats["q01"])
    high = np.array(proprio_stats["q99"])
    # Same formula as RLDS: clip(2 * (x - low) / (high - low) - 1, -1, 1)
    normalized = np.clip(2 * (proprio - low) / (high - low + 1e-8) - 1, -1, 1)
    return normalized


def get_bridge_action(
    vlm,
    bridge,
    stage1_models,
    images: list,
    instruction: str,
    proprio: np.ndarray,
    device: torch.device,
    stats: dict = None,
):
    """
    Run Stage 2 Bridge inference.

    Args:
        vlm: InternVL3 model with LoRA
        bridge: LatentActionAligner
        stage1_models: Stage1MSRQModels
        images: List of PIL Images [primary, wrist]
        instruction: Task instruction string
        proprio: Proprio state (8,)
        device: torch device
        stats: Dataset statistics for denormalization

    Returns:
        actions: (8, 7) numpy array - 8-step action chunk
    """
    with torch.no_grad():
        # 1. VLM forward: extract all 24 layers
        hidden_states, token_info = vlm.extract_all_layers(images, instruction)

        # 2. Extract image and text features
        image_mask = token_info['image_mask'][0]
        text_mask = token_info['text_mask'][0]
        C_R = hidden_states[:, :, image_mask, :].float()
        C_text = hidden_states[:, :, text_mask, :].float()

        # 3. Prepare proprio (normalize to [-1,1] same as RLDS training)
        proprio_normalized = normalize_proprio(proprio, stats)
        proprio_tensor = torch.tensor(proprio_normalized, dtype=torch.float32).unsqueeze(0).to(device)

        # 4. Bridge forward
        z_q_pred, _ = bridge(C_R, proprio_tensor, multi_layer_text=C_text)

        # 5. Decode to actions
        actions = stage1_models.decode(z_q_pred)  # (1, 8, 7)

    actions = actions.cpu().numpy()[0]  # (8, 7)

    # Denormalize if stats available
    if stats is not None:
        actions = denormalize_actions(actions, stats)

    return actions


def center_crop_and_resize(img_pil: Image.Image, resize_size: int, crop_scale: float = 0.9) -> Image.Image:
    """Center crop image by crop_scale, then resize to resize_size. Matches training RandomResizedCrop."""
    w, h = img_pil.size
    crop_w, crop_h = int(w * crop_scale), int(h * crop_scale)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    img_pil = img_pil.crop((left, top, left + crop_w, top + crop_h))
    return img_pil.resize((resize_size, resize_size), Image.BILINEAR)


def prepare_observation(obs, resize_size=224, center_crop=True):
    """Prepare observation for policy input."""
    # Get images from observation
    img = get_libero_image(obs)
    wrist_img = get_libero_wrist_image(obs)

    # Convert to PIL, optionally center crop, then resize
    img_pil = Image.fromarray(img)
    wrist_pil = Image.fromarray(wrist_img)
    if center_crop:
        img_pil = center_crop_and_resize(img_pil, resize_size)
        wrist_pil = center_crop_and_resize(wrist_pil, resize_size)
    else:
        img_pil = img_pil.resize((resize_size, resize_size), Image.BILINEAR)
        wrist_pil = wrist_pil.resize((resize_size, resize_size), Image.BILINEAR)

    # Get proprio state
    proprio = np.concatenate([
        obs["robot0_eef_pos"],
        quat2axisangle(obs["robot0_eef_quat"]),
        obs["robot0_gripper_qpos"]
    ])

    return [img_pil, wrist_pil], proprio, img


def process_action(action):
    """Process action before sending to LIBERO environment."""
    # Normalize gripper action [0,1] -> [-1,+1]
    action = normalize_gripper_action(action, binarize=True)
    # Invert gripper: training data uses 0=close/1=open, LIBERO expects -1=open/+1=close
    action = invert_gripper_action(action)
    return action


def run_episode(
    cfg: BridgeStage2EvalConfig,
    env,
    task_description: str,
    vlm,
    bridge,
    stage1_models,
    device: torch.device,
    stats: dict = None,
    initial_state=None,
    log_file=None,
):
    """Run a single episode in the environment."""
    # Reset environment
    env.reset()

    # Set initial state if provided
    if initial_state is not None:
        obs = env.set_init_state(initial_state)
    else:
        obs = env.get_observation()

    # Initialize action queue
    action_queue = deque(maxlen=cfg.num_open_loop_steps)

    # Setup
    t = 0
    replay_images = []
    max_steps = TASK_MAX_STEPS[cfg.task_suite_name]

    # Run episode
    success = False
    try:
        while t < max_steps + cfg.num_steps_wait:
            # Wait for objects to stabilize
            if t < cfg.num_steps_wait:
                obs, reward, done, info = env.step(get_libero_dummy_action("leap"))
                t += 1
                continue

            # Prepare observation
            images, proprio, img_for_replay = prepare_observation(obs, center_crop=cfg.center_crop)
            replay_images.append(img_for_replay)

            # If action queue is empty, query model
            # exec_horizon controls how many steps to execute before re-query
            # e.g., exec_horizon=4 means: predict 8 steps, execute first 4, then re-query
            if len(action_queue) == 0:
                actions = get_bridge_action(
                    vlm, bridge, stage1_models,
                    images, task_description, proprio,
                    device, stats,
                )
                # Only use first exec_horizon actions
                action_queue.extend(actions[:cfg.exec_horizon])

            # Get action from queue
            action = action_queue.popleft()

            # Process action
            action = process_action(action)

            # Execute action in environment
            obs, reward, done, info = env.step(action.tolist())
            if done:
                success = True
                break
            t += 1

    except Exception as e:
        log_message(f"Episode error: {e}", log_file)
        import traceback
        traceback.print_exc()

    return success, replay_images


def run_task(
    cfg: BridgeStage2EvalConfig,
    task_suite,
    task_id: int,
    vlm,
    bridge,
    stage1_models,
    device: torch.device,
    stats: dict = None,
    total_episodes=0,
    total_successes=0,
    log_file=None,
):
    """Run evaluation for a single task."""
    task = task_suite.get_task(task_id)

    # Get initial states
    initial_states = task_suite.get_task_init_states(task_id)
    all_initial_states = None

    if cfg.initial_states_path != "DEFAULT":
        with open(cfg.initial_states_path, "r") as f:
            all_initial_states = json.load(f)

    # Initialize environment
    env, task_description = get_libero_env(task, "leap", resolution=cfg.env_img_res)

    # Language ablation: replace instruction with empty string
    instruction_for_model = "" if cfg.blank_instruction else task_description

    # Run episodes
    task_episodes, task_successes = 0, 0
    for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task), desc=f"Task {task_id}"):
        log_message(f"\nTask: {task_description}" + (" [BLANK INSTRUCTION]" if cfg.blank_instruction else ""), log_file)

        # Get initial state
        if cfg.initial_states_path == "DEFAULT":
            initial_state = initial_states[episode_idx]
        else:
            initial_states_task_key = task_description.replace(" ", "_")
            episode_key = f"demo_{episode_idx}"

            if not all_initial_states[initial_states_task_key][episode_key]["success"]:
                log_message(f"Skipping episode {episode_idx} (failed expert demo)", log_file)
                continue

            initial_state = np.array(all_initial_states[initial_states_task_key][episode_key]["initial_state"])

        log_message(f"Starting episode {task_episodes + 1}...", log_file)

        # Run episode
        success, replay_images = run_episode(
            cfg, env, instruction_for_model,
            vlm, bridge, stage1_models,
            device, stats, initial_state, log_file,
        )

        # Update counters
        task_episodes += 1
        total_episodes += 1
        if success:
            task_successes += 1
            total_successes += 1

        # Save replay video
        save_rollout_video(
            replay_images, total_episodes, success=success,
            task_description=task_description, log_file=log_file,
            save_version=cfg.save_version,
        )

        # Log results
        log_message(f"Success: {success}", log_file)
        log_message(f"Episodes: {total_episodes}, Successes: {total_successes} "
                    f"({total_successes / total_episodes * 100:.1f}%)", log_file)

    # Task summary
    task_success_rate = task_successes / task_episodes if task_episodes > 0 else 0
    log_message(f"Task {task_id} success rate: {task_success_rate:.2%}", log_file)

    # Close environment
    env.close()
    del env

    # Log to wandb
    if cfg.use_wandb:
        wandb.log({
            f"success_rate/{task_description}": task_success_rate,
            f"num_episodes/{task_description}": task_episodes,
        })

    return total_episodes, total_successes


def setup_logging(cfg: BridgeStage2EvalConfig):
    """Set up logging to file and wandb."""
    run_id = f"EVAL-{cfg.task_suite_name}-bridge-stage2-{DATE_TIME}"
    if cfg.run_id_note:
        run_id += f"--{cfg.run_id_note}"

    os.makedirs(cfg.local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(cfg.local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    logger.info(f"Logging to: {local_log_filepath}")

    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    return log_file, local_log_filepath, run_id


@draccus.wrap()
def eval_libero_bridge_stage2(cfg: BridgeStage2EvalConfig) -> float:
    """Main function to evaluate Stage 2 Bridge on LIBERO benchmark."""
    # Validate
    assert cfg.bridge_checkpoint, "bridge_checkpoint must be specified!"
    assert cfg.stage1_checkpoint, "stage1_checkpoint must be specified!"

    # Set robot constants
    set_robot_constants()

    # Set random seed
    set_seed_everywhere(cfg.seed)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load models
    vlm, bridge, stage1_models, saved_config = load_models(cfg, device)

    # Load dataset statistics
    checkpoint_path = Path(cfg.bridge_checkpoint)
    stats = load_dataset_statistics(checkpoint_path, cfg.task_suite_name)
    if stats is not None:
        logger.info(f"Dataset statistics loaded for {cfg.task_suite_name}")
    else:
        logger.warning(f"No dataset statistics found — actions will NOT be denormalized!")

    # Setup logging
    log_file, local_log_filepath, run_id = setup_logging(cfg)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks = task_suite.n_tasks

    log_message(f"Task suite: {cfg.task_suite_name} ({num_tasks} tasks)", log_file)
    log_message(f"Trials per task: {cfg.num_trials_per_task}", log_file)
    log_message(f"Open-loop steps: {cfg.num_open_loop_steps} (exec_horizon: {cfg.exec_horizon})", log_file)

    # Run evaluation
    total_episodes, total_successes = 0, 0
    if cfg.task_id is not None:
        task_ids = [cfg.task_id]
        log_message(f"Running single task: {cfg.task_id}", log_file)
    else:
        task_ids = list(range(num_tasks))
    for task_id in tqdm.tqdm(task_ids, desc="Tasks"):
        total_episodes, total_successes = run_task(
            cfg, task_suite, task_id,
            vlm, bridge, stage1_models,
            device, stats,
            total_episodes, total_successes,
            log_file,
        )

    # Final results
    final_success_rate = total_successes / total_episodes if total_episodes > 0 else 0

    log_message("\n" + "=" * 50, log_file)
    log_message("Final Results:", log_file)
    log_message(f"  Total episodes: {total_episodes}", log_file)
    log_message(f"  Total successes: {total_successes}", log_file)
    log_message(f"  Overall success rate: {final_success_rate:.2%}", log_file)
    log_message("=" * 50, log_file)

    # Log to wandb
    if cfg.use_wandb:
        wandb.log({
            "success_rate/total": final_success_rate,
            "num_episodes/total": total_episodes,
        })
        wandb.save(local_log_filepath)

    # Close log file
    if log_file:
        log_file.close()

    return final_success_rate


if __name__ == "__main__":
    eval_libero_bridge_stage2()

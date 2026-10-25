"""
run_calvin_eval_bridge_stage2.py

Evaluates a trained Stage 2 policy on the CALVIN ABC→D benchmark.

Pipeline:
    1. InternVL3 + LoRA → multi_layer_hidden_states
    2. LatentActionAligner → z_q_pred
    3. Stage1 MSRQ Decoder → actions

Requires the CALVIN repo (calvin_env + calvin_agent installed) and $CALVIN_ROOT pointing to it;
only dataset/<calvin_dataset>/validation/.hydra/merged_config.yaml is read from the dataset.
"""

import copy
import json
import logging
import os
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import draccus
import hydra
import numpy as np
import torch
from moviepy.editor import ImageSequenceClip
from omegaconf import OmegaConf
from PIL import Image
from pytorch_lightning import seed_everything
from termcolor import colored
from tqdm.auto import tqdm

# Append project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import (
    count_success,
    get_env_state_for_initial_condition,
    get_log_dir,
)

os.environ["FFMPEG_BINARY"] = "auto-detect"

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


@dataclass
class CalvinBridgeEvalConfig:
    """Configuration for Stage 2 Bridge CALVIN evaluation."""
    # fmt: off

    # ===== Model Paths =====
    bridge_checkpoint: Union[str, Path] = ""        # Stage 2 checkpoint directory
    stage1_checkpoint: Union[str, Path] = ""        # Stage 1 MSRQ checkpoint
    vlm_model_name: str = "OpenGVLab/InternVL3-1B-hf"

    # ===== Architecture (loaded from config.json) =====
    action_dim: int = 7
    action_horizon: int = 8
    proprio_dim: int = 8
    num_codes: int = 256
    code_dim: int = 32
    num_rvq_levels: int = 4

    # ===== CALVIN Environment =====
    calvin_path: str = "calvin"             # CALVIN repo root (used when $CALVIN_ROOT is not set)
    calvin_dataset: str = "task_ABC_D"      # CALVIN dataset split
    num_sequences: int = 1000               # Number of evaluation sequences
    ep_len: int = 360                       # Max steps per subtask

    # ===== Inference =====
    exec_horizon: int = 8             # Execute this many steps before re-query
    num_images_in_input: int = 2      # Primary + gripper
    center_crop: bool = False

    # ===== Logging =====
    run_id_note: Optional[str] = None
    local_log_dir: str = "./experiments/logs"
    use_wandb: bool = False
    wandb_entity: str = "your-wandb-entity"
    wandb_project: str = "bridge-stage2-calvin-eval"

    seed: int = 7
    save_version: str = "bridge-stage2-calvin"
    debug: bool = False

    # fmt: on


def set_robot_constants():
    """Set robot constants for CALVIN."""
    import leap.vla.constants as vla_constants
    vla_constants.ROBOT_PLATFORM = "CALVIN"
    vla_constants.NUM_ACTIONS_CHUNK = 8
    vla_constants.ACTION_DIM = 7
    vla_constants.PROPRIO_DIM = 8


def load_models(cfg: CalvinBridgeEvalConfig, device: torch.device):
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

    logger.info(f"Model config: vlm_dim={vlm_dim}, code_dim={code_dim}, "
                f"num_levels={num_levels}, num_codes={num_codes}")

    # ===== 1. Load InternVL3 =====
    logger.info(f"[1/3] Loading InternVL3 from {cfg.vlm_model_name}...")
    attn_implementation = saved_config.get("attn_implementation", None)
    vlm = InternVL3(
        model_name=cfg.vlm_model_name,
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
    logger.info(f"[3/3] Loading LatentActionAligner from {cfg.bridge_checkpoint}...")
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


def load_dataset_statistics(checkpoint_path: Path):
    """Load dataset statistics for action denormalization."""
    stats_file = checkpoint_path / "dataset_statistics.json"
    if stats_file.exists():
        with open(stats_file, 'r') as f:
            stats = json.load(f)

        # Try calvin_abc key first, then first available
        for key in ["calvin_abc", "calvin_abc_rlds", "calvin"]:
            if key in stats:
                logger.info(f"Using dataset stats key: {key}")
                return stats[key]

        # Return first available
        logger.warning(f"No expected CALVIN key found in stats, using first available")
        return list(stats.values())[0] if stats else None

    logger.warning(f"No dataset_statistics.json found at {checkpoint_path}")
    return None


def denormalize_actions(actions: np.ndarray, stats: dict) -> np.ndarray:
    """Denormalize actions from [-1, 1] to original range."""
    if stats is None:
        return actions

    action_stats = stats.get("action", stats)
    low = np.array(action_stats.get("q01", action_stats.get("min", [-1]*7)))
    high = np.array(action_stats.get("q99", action_stats.get("max", [1]*7)))
    mask = action_stats.get("mask", [True]*6 + [False])

    denorm = actions.copy()
    for dim in range(len(mask)):
        if mask[dim]:
            denorm[..., dim] = (actions[..., dim] + 1) / 2 * (high[dim] - low[dim]) + low[dim]

    return denorm


def normalize_proprio(proprio: np.ndarray, stats: dict) -> np.ndarray:
    """Normalize proprio to [-1, 1] using q01/q99."""
    if stats is None:
        return proprio
    proprio_stats = stats.get("proprio", None)
    if proprio_stats is None:
        return proprio
    low = np.array(proprio_stats["q01"])
    high = np.array(proprio_stats["q99"])
    normalized = np.clip(2 * (proprio - low) / (high - low + 1e-8) - 1, -1, 1)
    return normalized


def center_crop_image(image: Image.Image, crop_scale: float = 0.9) -> Image.Image:
    """Center crop image matching old evaluate_calvin.py behavior.

    Uses sqrt(crop_scale) for each spatial dimension (same as tf.image.crop_and_resize
    in the old pipeline). Does NOT resize — InternVL3 processor handles resize to 448.
    """
    w, h = image.size
    frac = float(np.sqrt(crop_scale))  # sqrt(0.9) ≈ 0.9487
    crop_w, crop_h = int(w * frac), int(h * frac)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h))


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
    Run Stage 2 inference.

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

        # 3. Prepare proprio
        proprio_normalized = normalize_proprio(proprio, stats)
        proprio_tensor = torch.tensor(proprio_normalized, dtype=torch.float32).unsqueeze(0).to(device)

        # 4. Aligner forward: predict z_q
        z_q_pred, _ = bridge(C_R, proprio_tensor, multi_layer_text=C_text)

        # 5. Stage1 Decoder: z_q → actions
        actions = stage1_models.decode(z_q_pred)  # (1, 8, 7)

    actions = actions.cpu().numpy()[0]  # (8, 7)

    # Denormalize if stats available
    if stats is not None:
        actions = denormalize_actions(actions, stats)

    return actions


def process_action(action: np.ndarray) -> np.ndarray:
    """Process action before sending to CALVIN environment.

    Matches old evaluate_calvin.py gripper chain:
        step():  1 - g
        normalize_gripper(binarize=True):  2x-1, sign
        invert_gripper:  *(-1)
    Net effect: g >= 0.5 → +1,  g < 0.5 → -1
    """
    processed = action.copy()
    # Binarize gripper to 0 or 1 (bridge outputs continuous values after denorm)
    processed[-1] = 1.0 if processed[-1] >= 0.5 else 0.0
    # Map to CALVIN range: 0 -> -1, 1 -> +1
    processed[-1] = 2 * processed[-1] - 1
    return processed


def make_env(dataset_path, observation_space, device):
    """Create CALVIN environment."""
    val_folder = Path(dataset_path) / "validation"
    from experiments.robot.calvin.calvin_env_wrapper import CalvinEnvWrapperRaw
    env = CalvinEnvWrapperRaw(val_folder, observation_space, device)
    return env


def print_and_save(results, sequences, eval_result_path, task_name=None, epoch=None):
    """Print and save evaluation results."""
    current_data = {}
    print(f"Results for Epoch {epoch}:")
    avg_seq_len = np.mean(results)
    chain_sr = {i + 1: sr for i, sr in enumerate(count_success(results))}
    print(f"Average successful sequence length: {avg_seq_len}")
    print("Success rates for i instructions in a row:")
    for i, sr in chain_sr.items():
        print(f"{i}: {sr * 100:.1f}%")

    cnt_success = Counter()
    cnt_fail = Counter()

    for result, (_, sequence) in zip(results, sequences):
        for successful_tasks in sequence[:result]:
            cnt_success[successful_tasks] += 1
        if result < len(sequence):
            failed_task = sequence[result]
            cnt_fail[failed_task] += 1

    total = cnt_success + cnt_fail
    task_info = {}
    for task in total:
        task_info[task] = {"success": cnt_success[task], "total": total[task]}
        print(f"{task}: {cnt_success[task]} / {total[task]} |  SR: {cnt_success[task] / total[task] * 100:.1f}%")

    data = {"avg_seq_len": avg_seq_len, "chain_sr": chain_sr, "task_info": task_info}
    current_data[epoch] = data

    if task_name and not os.path.isdir(f'./{task_name}'):
        os.mkdir(f'./{task_name}')
    if task_name:
        with open(f'./{task_name}/split_{torch.cuda.current_device()}.json', "w") as file:
            json.dump(chain_sr, file)

    print()
    with open(eval_result_path, "w") as file:
        json.dump(current_data, file)


def infer_actions(obs, lang_annotation, vlm, bridge, stage1_models, device, stats,
                   center_crop=False):
    """Prepare observation and run bridge inference. Returns list of 8 action arrays."""
    # Prepare images (keep original size, InternVL3 processor handles resize to 448)
    static_img = obs["rgb_obs"]["rgb_static"]   # (200, 200, 3)
    gripper_img = obs["rgb_obs"]["rgb_gripper"]  # (84, 84, 3)

    static_pil = Image.fromarray(static_img)
    gripper_pil = Image.fromarray(gripper_img)

    if center_crop:
        static_pil = center_crop_image(static_pil)
        gripper_pil = center_crop_image(gripper_pil)

    images = [static_pil, gripper_pil]

    # Prepare proprio: EE pos (3) + EE euler (3) + gripper width (1) + gripper action (1) = 8
    proprio = np.concatenate([
        obs["robot_obs"][:7],
        obs["robot_obs"][-1:]
    ])

    # Get 8-step action chunk
    actions = get_bridge_action(
        vlm, bridge, stage1_models,
        images, lang_annotation, proprio,
        device, stats,
    )  # (8, 7)

    return [actions[i] for i in range(len(actions))]


def _step_and_check(env, action, obs, img_dict, task_oracle, start_info, subtask,
                     eval_dir, sequence_i, subtask_i):
    """Execute one env step, record image, check success. Returns (obs, info, success_or_None)."""
    action = process_action(action)
    obs, reward, done, current_info = env.step(action.tolist())

    img_dict['static'].append(copy.deepcopy(obs['rgb_obs']['rgb_static']))
    img_dict['gripper'].append(copy.deepcopy(obs['rgb_obs']['rgb_gripper']))

    current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})
    if len(current_task_info) > 0:
        print(colored("success", "green"), end=" ")
        for key in img_dict.keys():
            clip = ImageSequenceClip(img_dict[key], fps=50)
            clip.write_videofile(
                os.path.join(eval_dir, f'{sequence_i}-{subtask_i}-{subtask}-{key}-succ.mp4'),
                fps=50, codec='libx264', bitrate="5000k",
            )
        return obs, current_info, True

    return obs, current_info, None


def rollout_hi3(
    env, vlm, bridge, stage1_models,
    task_oracle, subtask, val_annotations,
    device, stats, cfg,
    debug, eval_dir, subtask_i, sequence_i,
):
    """Run a single subtask rollout with temporal aggregation (3 inferences per iteration).

    Faithfully follows the rollout_hi3 logic from evaluate_calvin.py:
    - 80 iterations × 10 env steps = 800 max steps
    - 3 inferences per iteration, actions averaged across overlapping predictions
    """
    if debug:
        print(f"{subtask} ", end="")
        time.sleep(0.5)

    obs = env.get_obs()
    lang_annotation = val_annotations[subtask][0]
    start_info = env.get_info()

    img_dict = {'static': [], 'gripper': []}

    for step in range(80):
        action_buffers = [None, None, None]

        # --- Inference 0 ---
        action_buffers[0] = infer_actions(
            obs, lang_annotation, vlm, bridge, stage1_models,
            device, stats,
            center_crop=cfg.center_crop)
        action = action_buffers[0][0]
        obs, _, success = _step_and_check(
            env, action, obs, img_dict, task_oracle, start_info, subtask,
            eval_dir, sequence_i, subtask_i)
        if success:
            return True

        # --- Inference 1 ---
        action_buffers[1] = infer_actions(
            obs, lang_annotation, vlm, bridge, stage1_models,
            device, stats,
            center_crop=cfg.center_crop)
        action = (action_buffers[0][1] + action_buffers[1][0]) / 2
        obs, _, success = _step_and_check(
            env, action, obs, img_dict, task_oracle, start_info, subtask,
            eval_dir, sequence_i, subtask_i)
        if success:
            return True

        # --- Inference 2 ---
        action_buffers[2] = infer_actions(
            obs, lang_annotation, vlm, bridge, stage1_models,
            device, stats,
            center_crop=cfg.center_crop)
        action = (action_buffers[0][2] + action_buffers[1][1] + action_buffers[2][0]) / 3
        obs, _, success = _step_and_check(
            env, action, obs, img_dict, task_oracle, start_info, subtask,
            eval_dir, sequence_i, subtask_i)
        if success:
            return True

        # --- Execute remaining averaged actions (t=2..6) ---
        for t in range(2, 7):
            action = (action_buffers[0][t] + action_buffers[1][t-1] + action_buffers[2][t-2]) / 3
            obs, _, success = _step_and_check(
                env, action, obs, img_dict, task_oracle, start_info, subtask,
                eval_dir, sequence_i, subtask_i)
            if success:
                return True

        # --- Tail actions ---
        action = (action_buffers[1][7] + action_buffers[2][6]) / 2
        obs, _, success = _step_and_check(
            env, action, obs, img_dict, task_oracle, start_info, subtask,
            eval_dir, sequence_i, subtask_i)
        if success:
            return True

        action = action_buffers[2][7]
        obs, _, success = _step_and_check(
            env, action, obs, img_dict, task_oracle, start_info, subtask,
            eval_dir, sequence_i, subtask_i)
        if success:
            return True

    print(colored("fail", "red"), end=" ")
    for key in img_dict.keys():
        clip = ImageSequenceClip(img_dict[key], fps=50)
        clip.write_videofile(
            os.path.join(eval_dir, f'{sequence_i}-{subtask_i}-{subtask}-{key}-fail.mp4'),
            fps=50, codec='libx264', bitrate="5000k",
        )
    return False


def evaluate_sequence(
    env, vlm, bridge, stage1_models, task_oracle,
    initial_state, eval_sequence, val_annotations,
    device, stats, cfg,
    debug, eval_dir, sequence_i,
):
    """Evaluate a single sequence of 5 subtasks."""
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    success_counter = 0
    if debug:
        time.sleep(1)
        print()
        print(f"Evaluating sequence: {' -> '.join(eval_sequence)}")
        print("Subtask: ", end="")

    for subtask_i, subtask in enumerate(eval_sequence):
        success = rollout_hi3(
            env, vlm, bridge, stage1_models, task_oracle,
            subtask, val_annotations,
            device, stats, cfg,
            debug, eval_dir, subtask_i, sequence_i,
        )
        if success:
            success_counter += 1
        else:
            return success_counter

    return success_counter


def evaluate_policy(
    vlm, bridge, stage1_models,
    env, device, stats, cfg,
    eval_sr_path, eval_result_path,
    eval_dir, calvin_root,
):
    """Run full CALVIN evaluation."""
    conf_dir = Path(calvin_root) / "calvin_models" / "conf"
    task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    task_oracle = hydra.utils.instantiate(task_cfg)
    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")

    eval_dir = get_log_dir(eval_dir)
    eval_sequences = get_sequences(cfg.num_sequences)

    results = []
    if not cfg.debug:
        eval_sequences_iter = tqdm(eval_sequences, position=0, leave=True)
    else:
        eval_sequences_iter = eval_sequences

    for sequence_i, (initial_state, eval_sequence) in enumerate(eval_sequences_iter):
        result = evaluate_sequence(
            env, vlm, bridge, stage1_models, task_oracle,
            initial_state, eval_sequence, val_annotations,
            device, stats, cfg,
            cfg.debug, eval_dir, sequence_i,
        )
        results.append(result)

        if not cfg.debug:
            success_list = count_success(results)
            with open(eval_sr_path, 'a') as f:
                line = f"{sequence_i}/{cfg.num_sequences}: "
                for sr in success_list:
                    line += f"{sr:.3f} | "
                line += "\n"
                f.write(line)
            eval_sequences_iter.set_description(
                " ".join([f"{i + 1}/5 : {v * 100:.1f}% |" for i, v in enumerate(success_list)]) + "|"
            )

    print_and_save(results, eval_sequences, eval_result_path, cfg.save_version, None)
    return results


@draccus.wrap()
def main(cfg: CalvinBridgeEvalConfig):
    """Main function to evaluate Stage 2 on the CALVIN ABC→D benchmark."""
    assert cfg.bridge_checkpoint, "bridge_checkpoint must be specified!"
    assert cfg.stage1_checkpoint, "stage1_checkpoint must be specified!"

    # Set robot constants
    set_robot_constants()

    # Set seed
    seed_everything(cfg.seed)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load models
    vlm, bridge, stage1_models, saved_config = load_models(cfg, device)

    # Load dataset statistics
    checkpoint_path = Path(cfg.bridge_checkpoint)
    stats = load_dataset_statistics(checkpoint_path)
    if stats is not None:
        logger.info("Dataset statistics loaded for CALVIN")
    else:
        logger.warning("No dataset statistics found — actions will NOT be denormalized!")

    # Setup eval directory
    current_time = time.strftime("%Y-%m-%d_%H-%M-%S")
    ckpt_name = Path(cfg.bridge_checkpoint).name
    eval_dir = f'./evaluation_results/calvin/{current_time}_{cfg.save_version}_{ckpt_name}/'
    os.makedirs(eval_dir, exist_ok=True)

    eval_sr_path = os.path.join(eval_dir, "success_rate.txt")
    eval_result_path = os.path.join(eval_dir, "result.json")

    logger.info(f"Eval dir: {eval_dir}")
    logger.info(f"Bridge checkpoint: {cfg.bridge_checkpoint}")
    logger.info(f"Stage1 checkpoint: {cfg.stage1_checkpoint}")
    logger.info(f"Num sequences: {cfg.num_sequences}")
    logger.info(f"Exec horizon: {cfg.exec_horizon}")

    # Setup CALVIN environment
    observation_space = {
        'rgb_obs': ['rgb_static', 'rgb_gripper'],
        'depth_obs': ['depth_static', 'depth_gripper'],
        'state_obs': ['robot_obs'],
        'actions': ['rel_actions'],
        'language': ['language'],
    }
    calvin_root = os.environ.get("CALVIN_ROOT", cfg.calvin_path)
    logger.info(f"CALVIN root: {calvin_root}")
    dataset_path = os.path.join(calvin_root, 'dataset', cfg.calvin_dataset)
    env = make_env(dataset_path, observation_space, device)

    # Run evaluation
    results = evaluate_policy(
        vlm, bridge, stage1_models,
        env, device, stats, cfg,
        eval_sr_path, eval_result_path,
        eval_dir, calvin_root,
    )

    # Print final results
    avg_seq_len = np.mean(results)
    chain_sr = count_success(results)
    logger.info("=" * 50)
    logger.info("Final CALVIN ABC→D Results:")
    logger.info(f"  Average sequence length: {avg_seq_len:.3f}")
    for i, sr in enumerate(chain_sr):
        logger.info(f"  {i+1} task(s) in a row: {sr * 100:.1f}%")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()

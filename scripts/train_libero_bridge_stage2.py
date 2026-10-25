#!/usr/bin/env python3
"""
Train Latent Action Aligner for MSRQ Latent Prediction (Stage 2)

This script trains a bridge network that predicts MSRQ latent codes from
VLM features using the ActionQuery mechanism.

Usage:
    # Single GPU
    python scripts/train_libero_bridge_stage2.py

    # Multi-GPU with torchrun
    torchrun --standalone --nnodes 1 --nproc-per-node 4 \
        scripts/train_libero_bridge_stage2.py

    # With custom config
    python scripts/train_libero_bridge_stage2.py --config configs/bridge_custom.yaml

    # Override config values
    python scripts/train_libero_bridge_stage2.py \
        --stage1_checkpoint /path/to/msrq.pt \
        --dataset_name libero_spatial_no_noops \
        --batch_size 32 \
        --learning_rate 2e-4
"""

import sys
from pathlib import Path
import argparse
import torch
import torch.distributed as dist

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import wandb (with error handling)
try:
    import wandb
    # Check if wandb is properly imported
    if not hasattr(wandb, 'init'):
        print("WARNING: wandb module found but missing 'init' attribute")
        WANDB_AVAILABLE = False
    else:
        WANDB_AVAILABLE = True
except (ImportError, AttributeError) as e:
    WANDB_AVAILABLE = False
    print(f"WARNING: wandb not available ({e}), logging will be disabled")

# Import config first to get robot_platform
from stage2_bridge.config import Stage2BridgeConfig


def set_robot_constants(robot_platform: str):
    """
    Manually set robot platform constants before importing from leap.vla.

    This avoids the automatic detection in constants.py which can be fooled by
    script filenames (e.g., "bridge" in filename triggers BRIDGE constants).
    """
    import leap.vla.constants as vla_constants

    # Map platform name to constants dict
    platform_map = {
        "LIBERO": vla_constants.LIBERO_CONSTANTS,
        "ALOHA": vla_constants.ALOHA_CONSTANTS,
        "BRIDGE": vla_constants.BRIDGE_CONSTANTS,
        "CALVIN": vla_constants.CALVIN_CONSTANTS,
    }

    if robot_platform == "LEROBOT":
        print(f"\n[Constants] LEROBOT platform — skipping RLDS constants\n")
        return

    if robot_platform not in platform_map:
        raise ValueError(f"Invalid robot_platform: {robot_platform}. Must be one of {list(platform_map.keys())}")

    # Get constants for platform
    constants = platform_map[robot_platform]

    # Override global constants
    vla_constants.ROBOT_PLATFORM = robot_platform
    vla_constants.NUM_ACTIONS_CHUNK = constants["NUM_ACTIONS_CHUNK"]
    vla_constants.ACTION_DIM = constants["ACTION_DIM"]
    vla_constants.PROPRIO_DIM = constants["PROPRIO_DIM"]
    vla_constants.ACTION_PROPRIO_NORMALIZATION_TYPE = constants["ACTION_PROPRIO_NORMALIZATION_TYPE"]

    print(f"\n[Constants] Manually set to {robot_platform}:")
    print(f"  NUM_ACTIONS_CHUNK = {vla_constants.NUM_ACTIONS_CHUNK}")
    print(f"  ACTION_DIM = {vla_constants.ACTION_DIM}")
    print(f"  PROPRIO_DIM = {vla_constants.PROPRIO_DIM}")
    print(f"  ACTION_PROPRIO_NORMALIZATION_TYPE = {vla_constants.ACTION_PROPRIO_NORMALIZATION_TYPE}")
    print()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Latent Action Aligner Stage 2")

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML file (overrides defaults)"
    )

    # Key paths
    parser.add_argument(
        "--stage1_checkpoint",
        type=str,
        default=None,
        help="Path to Stage 1 MSRQ checkpoint"
    )
    parser.add_argument(
        "--data_root_dir",
        type=str,
        default=None,
        help="Root directory containing RLDS datasets"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Dataset name"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory"
    )

    # Training hyperparameters
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None,
                        help="Gradient accumulation steps. Effective batch = batch_size * accum_steps * num_gpus")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--lambda_action", type=float, default=None)
    parser.add_argument("--max_steps", type=int, default=None)

    # Logging & Checkpoint
    parser.add_argument("--log_freq", type=int, default=None, help="Log frequency in steps")
    parser.add_argument("--save_freq", type=int, default=None, help="Save checkpoint frequency in steps")
    parser.add_argument("--eval_freq", type=int, default=None, help="Evaluation frequency in steps")

    # Data loading mode
    parser.add_argument(
        "--stage2_data_mode",
        type=str,
        choices=["cache", "direct", "rlds"],
        default=None,
        help="Data loading mode"
    )
    parser.add_argument(
        "--stage2_cache_dir",
        type=str,
        default=None,
        help="Cache directory (for 'cache' mode)"
    )

    # Logging
    parser.add_argument("--use_wandb", action="store_true", help="Use W&B logging")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--run_id_note", type=str, default=None)

    # Data format
    parser.add_argument("--data_format", type=str, default=None,
                        choices=["rlds", "lerobot"],
                        help="Data format: rlds or lerobot")
    parser.add_argument("--action_dim", type=int, default=None,
                        help="Action dimension (default from robot platform)")
    parser.add_argument("--proprio_dim", type=int, default=None,
                        help="Proprioception dimension (default from robot platform)")
    parser.add_argument("--num_images_in_input", type=int, default=None,
                        help="Number of input images (e.g. 3 for a three-camera setup)")
    parser.add_argument("--camera_views", type=str, nargs='+', default=None,
                        help="Camera view keys for LeRobot (e.g. observation.images.top_rgb)")
    parser.add_argument("--data_roots", type=str, nargs='+', default=None,
                        help="Multi-subset LeRobot mode: list of subset directories")
    parser.add_argument("--instructions", type=str, nargs='+', default=None,
                        help="Multi-subset LeRobot mode: per-subset instruction strings (matches data_roots)")
    parser.add_argument("--image_aug", action="store_true",
                        help="Enable per-sample image augmentation (ColorJitter only)")

    # Robot platform
    parser.add_argument(
        "--robot_platform",
        type=str,
        choices=["LIBERO", "ALOHA", "BRIDGE", "CALVIN", "LEROBOT"],
        default=None,
        help="Robot platform (overrides automatic detection)"
    )

    # VLM backbone
    parser.add_argument("--vlm_type", type=str, default=None,
                        choices=["internvl3"],
                        help="VLM backbone type: 'internvl3'")
    parser.add_argument("--vlm_model_name", type=str, default=None,
                        help="VLM model name or HuggingFace path")

    # Attention implementation
    parser.add_argument("--attn_implementation", type=str, default=None,
                        choices=["flash_attention_2", "sdpa"],
                        help="Attention implementation: 'flash_attention_2' or 'sdpa' (default: None = eager)")

    # LoRA
    parser.add_argument("--lora_rank", type=int, default=None, help="LoRA rank")
    parser.add_argument("--lora_dropout", type=float, default=None, help="LoRA dropout")
    parser.add_argument("--merge_lora_at_end", action="store_true", help="Merge LoRA weights at end")

    # Mixed Precision
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable bf16 autocast (default: enabled)")

    # Resume / Finetune
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Checkpoint directory to resume training from (e.g., outputs/.../checkpoint-50000)")
    parser.add_argument("--finetuned", type=str, default=None,
                        help="Checkpoint directory to load pretrained bridge+LoRA weights from (starts fresh optimizer/scheduler/step)")

    # Misc
    parser.add_argument("--seed", type=int, default=None)

    return parser.parse_args()


def create_config(args) -> Stage2BridgeConfig:
    """Create config from args."""
    # Load from YAML if provided
    if args.config is not None:
        print(f"Loading config from {args.config}")
        cfg = Stage2BridgeConfig.load_yaml(args.config)
    else:
        cfg = Stage2BridgeConfig()

    # Override with command line args
    if args.stage1_checkpoint is not None:
        cfg.stage1_checkpoint = args.stage1_checkpoint
    if args.data_root_dir is not None:
        cfg.data_root_dir = args.data_root_dir
    if args.dataset_name is not None:
        cfg.dataset_name = args.dataset_name
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.gradient_accumulation_steps is not None:
        cfg.gradient_accumulation_steps = args.gradient_accumulation_steps
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.lambda_action is not None:
        cfg.lambda_action = args.lambda_action
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.log_freq is not None:
        cfg.log_freq = args.log_freq
    if args.save_freq is not None:
        cfg.save_freq = args.save_freq
    if args.eval_freq is not None:
        cfg.eval_freq = args.eval_freq
    if args.stage2_data_mode is not None:
        cfg.stage2_data_mode = args.stage2_data_mode
    if args.stage2_cache_dir is not None:
        cfg.stage2_cache_dir = args.stage2_cache_dir
    if args.use_wandb:
        cfg.use_wandb = True
    if args.wandb_entity is not None:
        cfg.wandb_entity = args.wandb_entity
    if args.wandb_project is not None:
        cfg.wandb_project = args.wandb_project
    if args.run_id_note is not None:
        cfg.run_id_note = args.run_id_note
    if args.seed is not None:
        cfg.seed = args.seed
    if args.data_format is not None:
        cfg.data_format = args.data_format
    if args.action_dim is not None:
        cfg.action_dim = args.action_dim
    if args.proprio_dim is not None:
        cfg.proprio_dim = args.proprio_dim
    if args.num_images_in_input is not None:
        cfg.num_images_in_input = args.num_images_in_input
    if args.camera_views is not None:
        cfg.camera_views = args.camera_views
    if args.data_roots is not None:
        cfg.data_roots = args.data_roots
    if args.instructions is not None:
        cfg.instructions = args.instructions
        if cfg.data_roots is None or len(cfg.data_roots) != len(cfg.instructions):
            raise ValueError(
                f"--instructions length ({len(cfg.instructions)}) must match "
                f"--data_roots length ({len(cfg.data_roots) if cfg.data_roots else 0})"
            )
    if args.image_aug:
        cfg.image_aug = True
    if args.robot_platform is not None:
        cfg.robot_platform = args.robot_platform
    if args.attn_implementation is not None:
        cfg.attn_implementation = args.attn_implementation
    if args.lora_rank is not None:
        cfg.lora_rank = args.lora_rank
    if args.lora_dropout is not None:
        cfg.lora_dropout = args.lora_dropout
    if args.merge_lora_at_end:
        cfg.merge_lora_at_end = True
    if args.no_amp:
        cfg.use_amp = False

    # VLM type and model name
    if args.vlm_type is not None:
        cfg.vlm_type = args.vlm_type
    if args.vlm_model_name is not None:
        cfg.vlm_model_name = args.vlm_model_name

    # Auto-configure VLM-specific defaults (vlm_dim, num_vlm_layers, num_patches)
    if cfg.vlm_type != "internvl3":
        cfg.auto_configure_vlm()
    else:
        # For internvl3, update num_patches if num_images_in_input changed
        cfg.num_patches = 256 * cfg.num_images_in_input

    # Validate
    cfg.validate()

    return cfg


def main():
    """Main training function."""
    args = parse_args()
    cfg = create_config(args)

    # ===== CRITICAL: Set robot constants BEFORE importing leap modules =====
    set_robot_constants(cfg.robot_platform)

    # Now import modules that depend on constants (AFTER set_robot_constants)
    from stage2_bridge.models import (
        LatentActionAligner,
        Stage1MSRQModels,
    )
    from stage2_bridge.data import create_bridge_dataloader
    from stage2_bridge.training import Stage2BridgeTrainer
    from stage2_bridge.utils import set_seed, count_parameters, setup_distributed
    from leap.models.vlms.internvl3 import InternVL3

    # Setup distributed
    is_distributed, rank, world_size, device = setup_distributed()
    is_main = (rank == 0)

    # Set seed
    set_seed(cfg.seed + rank)

    if is_main:
        print(f"\n{'='*70}")
        print("Latent Action Aligner Stage 2 Training")
        print(f"{'='*70}\n")
        print(f"Stage 1 Checkpoint: {cfg.stage1_checkpoint}")
        print(f"Dataset: {cfg.dataset_name}")
        print(f"Data Mode: {cfg.stage2_data_mode}")
        print(f"Device: {device}")
        print(f"Distributed: {is_distributed} (Rank {rank}/{world_size})")
        print()

    # Initialize wandb
    if is_main and cfg.use_wandb:
        if not WANDB_AVAILABLE:
            print("WARNING: wandb requested but not available, disabling logging")
            cfg.use_wandb = False
        else:
            wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                name=f"Bridge-{cfg.dataset_name}",
                config=cfg.__dict__,
            )

    # ===== 1. Load VLM =====
    if is_main:
        print(f"\n[1/5] Loading VLM ({cfg.vlm_type}: {cfg.vlm_model_name})...")

    vlm = InternVL3(
        model_name=cfg.vlm_model_name,
        device=device,
        dtype=torch.bfloat16,
        load_model=True,
        attn_implementation=cfg.attn_implementation,
    )

    # Apply LoRA
    if is_main:
        print(f"\n[LoRA] Applying LoRA to VLM (rank={cfg.lora_rank}, dropout={cfg.lora_dropout})...")

    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=2 * cfg.lora_rank,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        init_lora_weights="gaussian",
    )

    vlm.model = get_peft_model(vlm.model, lora_config)

    if is_main:
        vlm.model.print_trainable_parameters()

    vlm.model.train()  # LoRA layers need train mode for dropout

    # Sync cfg with actual loaded VLM dims (supports any InternVL3/3.5 variant
    # without hardcoding VLM_DEFAULTS). Bridge is built below from cfg.vlm_dim,
    # so this has to happen before Bridge construction.
    if cfg.vlm_type == "internvl3":
        actual_dim = vlm.vlm_dim
        actual_layers = vlm.num_vlm_layers
        if is_main and (actual_dim != cfg.vlm_dim or actual_layers != cfg.num_vlm_layers):
            print(f"  [sync] VLM config: vlm_dim {cfg.vlm_dim} -> {actual_dim}, "
                  f"num_vlm_layers {cfg.num_vlm_layers} -> {actual_layers}")
        cfg.vlm_dim = actual_dim
        cfg.num_vlm_layers = actual_layers

    if is_main:
        count_parameters(vlm, f"VLM ({cfg.vlm_type})")
        print(f"  VLM dtype: {next(vlm.model.parameters()).dtype}")

    # ===== 2. Load Stage 1 Models =====
    if is_main:
        print("\n[2/5] Loading Stage 1 MSRQ Models...")

    stage1_models = Stage1MSRQModels(
        checkpoint_path=cfg.stage1_checkpoint,
        device=device,
        action_dim=cfg.action_dim,
        action_horizon=cfg.action_horizon,
        code_dim=cfg.code_dim,
        num_codes=cfg.num_prototypes,
        num_levels=cfg.num_levels,
    )

    # Sync cfg with auto-detected Stage 1 config
    cfg.code_dim = stage1_models.code_dim
    cfg.num_prototypes = stage1_models.num_codes
    cfg.num_levels = stage1_models.num_levels

    if is_main:
        count_parameters(stage1_models.encoder, "Stage 1 Encoder")
        count_parameters(stage1_models.decoder, "Stage 1 Decoder")
        print(f"  Stage1 dtype: {next(stage1_models.encoder.parameters()).dtype}")

    # ===== 3. Create Bridge Model =====
    if is_main:
        print("\n[3/5] Creating Bridge Model...")

    bridge = LatentActionAligner(
        vlm_dim=cfg.vlm_dim,
        code_dim=cfg.code_dim,
        action_horizon=cfg.action_horizon,
        num_patches=cfg.num_patches,
        num_vlm_layers=cfg.num_vlm_layers,
        proprio_dim=cfg.proprio_dim,
        num_heads=cfg.num_heads,
        dropout=cfg.dropout,
        num_levels=cfg.num_levels,
        num_codes=cfg.num_prototypes,
        num_text_queries=cfg.num_text_queries,
    ).to(device)

    if is_main:
        count_parameters(bridge, "Bridge")
        print(f"  Bridge dtype: {next(bridge.parameters()).dtype}")

    # Register frozen MSRQ components for the attention output head
    prototypes, temperatures, scales = stage1_models.get_msrq_components()
    bridge.action_head.register_msrq_components(prototypes, temperatures, scales)
    if is_main:
        print(f"  [AttnHead] Registered frozen MSRQ components ({cfg.num_levels} levels x {cfg.num_prototypes} prototypes)")
        for l in range(cfg.num_levels):
            print(f"    Level {l}: tau={temperatures[l].item():.4f}, scale={scales[l].item():.4f}")

    # ===== 4. Create Dataloader =====
    if is_main:
        print("\n[4/5] Creating Dataloader...")

    dataset, dataloader = create_bridge_dataloader(
        cfg=cfg,
        image_transform=None,  # InternVL3 processes images internally
        is_distributed=is_distributed,
        rank=rank,
        world_size=world_size,
    )

    if is_main:
        print(f"  Dataloader created with {len(dataset)} samples")

    # ===== 5. Create Trainer =====
    if is_main:
        print("\n[5/5] Creating Trainer...")
        print("\n" + "="*70)
        print("Mixed Precision Configuration:")
        print("="*70)
        print(f"  VLM (InternVL3):    {next(vlm.model.parameters()).dtype} (memory efficient)")
        print(f"  Bridge:             {next(bridge.parameters()).dtype} (precision critical)")
        if stage1_models is not None:
            print(f"  Stage1 (frozen):    {next(stage1_models.encoder.parameters()).dtype} (precision critical)")
        else:
            print(f"  Stage1:             None (raw action mode)")
        print(f"  Conversion:         VLM output (bf16) -> .float() -> Bridge (fp32)")
        print("="*70 + "\n")

    trainer = Stage2BridgeTrainer(
        cfg=cfg,
        vlm_model=vlm,
        bridge_model=bridge,
        stage1_models=stage1_models,
        dataloader=dataloader,
        device=device,
        is_distributed=is_distributed,
        rank=rank,
        world_size=world_size,
        dataset_statistics=getattr(dataset, 'dataset_statistics', None),
    )

    # ===== Load pretrained weights for finetuning (model only, no optimizer/scheduler) =====
    if args.finetuned is not None:
        if is_main:
            print(f"\n[Finetune] Loading pretrained weights from {args.finetuned}")
        trainer.load_pretrained(args.finetuned)

    # ===== Resume from checkpoint if specified =====
    if args.resume_from is not None:
        if is_main:
            print(f"\n[Resume] Loading checkpoint from {args.resume_from}")
        trainer.load_checkpoint(args.resume_from)

    # ===== Start Training =====
    if is_main:
        print(f"\n{'='*70}")
        print("Starting Training")
        print(f"{'='*70}\n")

    trainer.train()

    # Cleanup
    if is_distributed:
        dist.destroy_process_group()

    if is_main:
        print("\nTraining finished!")


if __name__ == "__main__":
    main()

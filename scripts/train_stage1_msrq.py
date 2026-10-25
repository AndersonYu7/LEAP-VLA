#!/usr/bin/env python3
"""
Train Stage 1 MSRQ Action Tokenizer

This script trains the MSRQ action tokenizer using a CNN + Transformer
encoder/decoder architecture.

Usage:
    # Single GPU
    python scripts/train_stage1_msrq.py

    # Multi-GPU with torchrun
    torchrun --standalone --nnodes 1 --nproc-per-node 2 \
        scripts/train_stage1_msrq.py

    # With custom config
    python scripts/train_stage1_msrq.py --config configs/stage1_msrq.yaml

    # Override config values
    python scripts/train_stage1_msrq.py \
        --dataset_name libero_spatial_no_noops \
        --batch_size 512 \
        --max_steps 10000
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
    WANDB_AVAILABLE = hasattr(wandb, 'init')
except (ImportError, AttributeError):
    WANDB_AVAILABLE = False

from stage1_msrq.config import Stage1MSRQConfig


def set_robot_constants(robot_platform: str):
    """
    Manually set robot platform constants before importing from leap.vla.

    This avoids the automatic detection in constants.py which can be fooled by
    script filenames.
    """
    import leap.vla.constants as vla_constants

    platform_map = {
        "LIBERO": vla_constants.LIBERO_CONSTANTS,
        "ALOHA": vla_constants.ALOHA_CONSTANTS,
        "BRIDGE": vla_constants.BRIDGE_CONSTANTS,
        "CALVIN": vla_constants.CALVIN_CONSTANTS,
    }

    if robot_platform == "LEROBOT":
        # LeRobot v2 datasets are not RLDS — skip constant setting
        print(f"\n[Constants] LEROBOT platform — skipping RLDS constants\n")
        return

    if robot_platform not in platform_map:
        raise ValueError(f"Invalid robot_platform: {robot_platform}. Must be one of {list(platform_map.keys())}")

    constants = platform_map[robot_platform]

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
    parser = argparse.ArgumentParser(description="Train Stage 1 MSRQ Action Tokenizer")

    # Config file
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config YAML file (overrides defaults)")

    # Paths
    parser.add_argument("--data_root_dir", type=str, default=None,
                        help="Root directory containing RLDS datasets")
    parser.add_argument("--dataset_name", type=str, default=None,
                        help="Dataset name")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory")

    # Architecture
    parser.add_argument("--action_dim", type=int, default=None)
    parser.add_argument("--action_horizon", type=int, default=None)
    parser.add_argument("--code_dim", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_codes", type=int, default=None)
    parser.add_argument("--num_levels", type=int, default=None)
    parser.add_argument("--temperature_min", type=float, default=None,
                        help="Temperature lower bound (e.g. 0.07)")
    parser.add_argument("--temperature_max", type=float, default=None,
                        help="Temperature upper bound (e.g. 0.5)")

    # Training
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples to cache from RLDS")

    # Logging
    parser.add_argument("--log_freq", type=int, default=None)
    parser.add_argument("--save_freq", type=int, default=None)
    parser.add_argument("--eval_freq", type=int, default=None)
    parser.add_argument("--use_wandb", action="store_true", help="Use W&B logging")
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--run_id_note", type=str, default=None)

    # Robot platform
    parser.add_argument("--robot_platform", type=str,
                        choices=["LIBERO", "ALOHA", "BRIDGE", "CALVIN", "LEROBOT"],
                        default=None, help="Robot platform")
    parser.add_argument("--data_format", type=str,
                        choices=["rlds", "lerobot"],
                        default=None, help="Data format: rlds or lerobot")

    # Misc
    parser.add_argument("--seed", type=int, default=None)

    # Resume
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint directory to resume from")

    return parser.parse_args()


def create_config(args) -> Stage1MSRQConfig:
    """Create config from args."""
    if args.config is not None:
        print(f"Loading config from {args.config}")
        cfg = Stage1MSRQConfig.load_yaml(args.config)
    else:
        cfg = Stage1MSRQConfig()

    # Override with command line args
    for field_name in [
        'data_root_dir', 'dataset_name', 'output_dir', 'robot_platform', 'data_format',
        'action_dim', 'action_horizon', 'code_dim', 'hidden_dim',
        'num_layers', 'num_codes', 'num_levels',
        'temperature_min', 'temperature_max',
        'batch_size', 'learning_rate', 'max_steps', 'warmup_steps',
        'max_samples', 'log_freq', 'save_freq', 'eval_freq',
        'wandb_entity', 'wandb_project', 'run_id_note', 'seed',
    ]:
        val = getattr(args, field_name, None)
        if val is not None:
            setattr(cfg, field_name, val)

    if args.use_wandb:
        cfg.use_wandb = True

    return cfg


def main():
    """Main training function."""
    args = parse_args()
    cfg = create_config(args)

    # ===== Set robot constants BEFORE importing leap modules =====
    set_robot_constants(cfg.robot_platform)

    # Now import modules that depend on constants
    from stage1_msrq.models import ActionEncoder, ActionDecoder
    from stage1_msrq.data import create_stage1_dataloader
    from stage1_msrq.training import Stage1Trainer
    from stage1_msrq.utils import set_seed, count_parameters, setup_distributed
    from leap.models.quantizers.msrq import MSRQ

    # Setup distributed
    is_distributed, rank, world_size, device = setup_distributed()
    is_main = (rank == 0)

    # Set seed
    set_seed(cfg.seed + rank)

    if is_main:
        print(f"\n{'='*70}")
        print("Stage 1 MSRQ Action Tokenizer Training")
        print(f"{'='*70}\n")
        print(f"Dataset: {cfg.dataset_name}")
        print(f"Device: {device}")
        print(f"Distributed: {is_distributed} (Rank {rank}/{world_size})")
        print()

    # Validate config
    cfg.validate()

    # Initialize wandb
    if is_main and cfg.use_wandb:
        if not WANDB_AVAILABLE:
            print("WARNING: wandb requested but not available, disabling logging")
            cfg.use_wandb = False
        else:
            wandb.init(
                entity=cfg.wandb_entity,
                project=cfg.wandb_project,
                name=f"Stage1-MSRQ-{cfg.dataset_name}",
                config=cfg.__dict__,
            )

    # ===== 1. Create Models =====
    # NOTE: Quantizer must be created BEFORE encoder/decoder to match
    # ablation1_quantization.py's torch random state consumption order.
    # Same seed + same init order = same initial weights.
    if is_main:
        print("[1/3] Creating models...")

    quantizer = MSRQ(
        num_codes=cfg.num_codes,
        code_dim=cfg.code_dim,
        num_levels=cfg.num_levels,
        temperature=cfg.temperature,
        learnable_temperature=cfg.learnable_temperature,
        learnable_scales=cfg.learnable_scales,
        entropy_reg_weight=cfg.entropy_reg_weight,
        temperature_min=cfg.temperature_min,
        temperature_max=cfg.temperature_max,
    ).to(device)

    encoder = ActionEncoder(
        action_dim=cfg.action_dim,
        code_dim=cfg.code_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
    ).to(device)

    decoder = ActionDecoder(
        action_dim=cfg.action_dim,
        code_dim=cfg.code_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
    ).to(device)

    if is_main:
        count_parameters(encoder, "Encoder")
        count_parameters(decoder, "Decoder")
        count_parameters(quantizer, "MSRQ Quantizer")

    # ===== 2. Create Dataloader =====
    if is_main:
        print("\n[2/3] Creating dataloader...")

    dataset, dataloader = create_stage1_dataloader(
        cfg=cfg,
        is_distributed=is_distributed,
        rank=rank,
        world_size=world_size,
    )

    if is_main:
        print(f"  Dataset size: {len(dataset)} samples")
        print(f"  Batches per epoch: {len(dataloader)}")

    # ===== 3. Create Trainer & Train =====
    if is_main:
        print("\n[3/3] Starting training...")

    trainer = Stage1Trainer(
        cfg=cfg,
        encoder=encoder,
        decoder=decoder,
        quantizer=quantizer,
        dataloader=dataloader,
        device=torch.device(device),
        is_distributed=is_distributed,
        rank=rank,
        world_size=world_size,
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()

    # Cleanup
    if is_distributed:
        dist.destroy_process_group()

    if is_main:
        print("\nTraining finished!")


if __name__ == "__main__":
    main()

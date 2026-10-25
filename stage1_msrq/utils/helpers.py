"""
Helper utilities
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module, name: str = "Model") -> tuple:
    """
    Count and print model parameters.

    Args:
        model: PyTorch model
        name: Model name for printing

    Returns:
        (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"{name}:")
    print(f"  Total parameters: {total / 1e6:.2f}M")
    print(f"  Trainable parameters: {trainable / 1e6:.2f}M")
    print(f"  Frozen parameters: {(total - trainable) / 1e6:.2f}M")

    return total, trainable


def setup_distributed():
    """
    Setup distributed training.

    Returns:
        is_distributed: Whether distributed training is enabled
        rank: Process rank
        world_size: Number of processes
        device: Device for this process
    """
    is_distributed = False
    rank = 0
    world_size = 1
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Check if running with torchrun
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        is_distributed = True
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Initialize process group (only if not already initialized)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                world_size=world_size,
                rank=rank,
            )

        # Set device
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"

        print(f"[Distributed] Rank {rank}/{world_size}, Device: {device}")

    return is_distributed, rank, world_size, device

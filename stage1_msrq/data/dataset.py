"""
Dataset for Stage 1 MSRQ Training

Caches actions from RLDS into RAM for fast training.
Stage 1 only needs GT actions (no images, no text).
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import tqdm
from torch.utils.data import DataLoader, Dataset

from leap.vla.datasets.lerobot import compute_bounds_q99, load_lerobot_frames, normalize_bounds_q99


class CachedActionsDataset(Dataset):
    """
    Lightweight dataset for Stage 1 training.

    Stage 1 only needs GT actions (no images, no text), so we pre-cache all
    actions from the RLDS dataset to avoid expensive image decoding.
    """

    def __init__(self, cached_actions: list, action_horizon: int = 8):
        """
        Args:
            cached_actions: List of action tensors, each (T, action_dim)
            action_horizon: Number of timesteps per sample
        """
        self.actions = cached_actions
        self.action_horizon = action_horizon

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        actions = self.actions[idx]

        # Ensure correct shape (T, action_dim)
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions).float()

        # Pad or truncate to action_horizon
        T = self.action_horizon
        if actions.shape[0] > T:
            actions = actions[:T]
        elif actions.shape[0] < T:
            # Repeat last action for padding
            pad_size = T - actions.shape[0]
            last_action = actions[-1:].expand(pad_size, -1)
            actions = torch.cat([actions, last_action], dim=0)

        return {"actions": actions}


def cache_actions_from_lerobot(
    cfg,
    world_size: int = 1,
    rank: int = 0,
) -> list:
    """
    Cache actions from LeRobot format dataset (parquet files).

    Args:
        cfg: Stage1MSRQConfig (uses data_root_dir as base path to the lerobot dataset)
        world_size: Number of DDP processes
        rank: Current process rank

    Returns:
        List of action arrays, each (action_horizon, action_dim)
    """
    data_dir = Path(cfg.data_root_dir)
    if rank == 0:
        print(f"\n[cache_actions_from_lerobot] Loading actions from {data_dir}...")

    # Load all per-frame parquet shards (shared LeRobot loader)
    df = load_lerobot_frames(data_dir)

    if rank == 0:
        print(f"    Total frames: {len(df)}, Episodes: {df['episode_index'].nunique()}")
        action_sample = df['action'].iloc[0]
        print(f"    Action dim: {len(action_sample)}")

    # Compute BOUNDS_Q99 normalization statistics from all actions (shared helper)
    all_actions = np.stack(df['action'].values)  # (N_total, action_dim)
    action_q01, action_q99 = compute_bounds_q99(all_actions)

    if rank == 0:
        print(f"    Action q01: {action_q01}")
        print(f"    Action q99: {action_q99}")

    # Group by episode and create sliding window action chunks
    action_horizon = cfg.action_horizon
    cached_actions = []

    for ep_idx in sorted(df['episode_index'].unique()):
        ep_df = df[df['episode_index'] == ep_idx].sort_values('frame_index')
        actions = np.stack(ep_df['action'].values)  # (T, action_dim)

        # Normalize actions to [-1, 1] using BOUNDS_Q99 (shared helper)
        actions = normalize_bounds_q99(actions, action_q01, action_q99)

        # Sliding window with step=1
        for start in range(len(actions)):
            end = start + action_horizon
            if end <= len(actions):
                chunk = actions[start:end]  # (action_horizon, action_dim)
            else:
                # Pad with last action
                chunk = actions[start:]
                pad_size = action_horizon - len(chunk)
                chunk = np.concatenate([chunk, np.tile(chunk[-1:], (pad_size, 1))], axis=0)
            cached_actions.append(chunk)

    if rank == 0:
        print(f"    Created {len(cached_actions)} action chunks (horizon={action_horizon})")
        print(f"    Normalization: BOUNDS_Q99 (actions -> [-1, 1])")

    # DDP sharding
    if world_size > 1:
        cached_actions = cached_actions[rank::world_size]
        if rank == 0:
            print(f"    After DDP sharding: {len(cached_actions)} per rank")

    # Limit samples
    if cfg.max_samples is not None:
        cached_actions = cached_actions[:cfg.max_samples]

    if rank == 0:
        action_dim = cached_actions[0].shape[-1]
        mem_mb = len(cached_actions) * action_horizon * action_dim * 4 / 1024 / 1024
        print(f"    Cached {len(cached_actions)} samples (~{mem_mb:.1f} MB)")

    return cached_actions


def cache_actions_from_rlds(
    cfg,
    world_size: int = 1,
    rank: int = 0,
) -> list:
    """
    Cache actions from RLDS dataset.

    Args:
        cfg: Stage1MSRQConfig
        world_size: Number of DDP processes
        rank: Current process rank

    Returns:
        List of action arrays
    """
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU')  # Use CPU for data loading

    from leap.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
    from leap.vla.datasets.rlds import make_interleaved_dataset
    from leap.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE, NUM_ACTIONS_CHUNK

    if rank == 0:
        print(f"\n[cache_actions_from_rlds] Caching actions from {cfg.dataset_name}...")
        print("    This is a one-time cost. Training will be MUCH faster after caching.\n")

    # Configure RLDS with minimal image processing
    if cfg.dataset_name in OXE_NAMED_MIXTURES:
        mixture_spec = OXE_NAMED_MIXTURES[cfg.dataset_name]
    else:
        mixture_spec = [(cfg.dataset_name, 1.0)]

    per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
        cfg.data_root_dir,
        mixture_spec,
        load_camera_views=("primary",),  # Minimal - still need one view for RLDS
        load_depth=False,
        load_proprio=False,
        load_language=False,
        action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
    )

    rlds_config = dict(
        traj_transform_kwargs=dict(
            window_size=1,
            future_action_window_size=NUM_ACTIONS_CHUNK - 1,
            skip_unlabeled=False,
            goal_relabeling_strategy="uniform",
        ),
        frame_transform_kwargs=dict(
            resize_size=(64, 64),  # Smallest possible to minimize image overhead
            num_parallel_calls=16,
        ),
        dataset_kwargs_list=per_dataset_kwargs,
        shuffle_buffer_size=10000,
        sample_weights=weights,
        balance_weights=True,
        traj_transform_threads=len(mixture_spec),
        traj_read_threads=len(mixture_spec),
        train=True,
    )

    dataset, dataset_length, _ = make_interleaved_dataset(**rlds_config)

    # Apply DDP sharding
    if world_size > 1:
        dataset = dataset.shard(num_shards=world_size, index=rank)
        dataset_length = dataset_length // world_size

    # Determine how many samples to cache
    if cfg.max_samples is not None:
        num_to_cache = min(cfg.max_samples, dataset_length)
    else:
        num_to_cache = dataset_length

    # Cache actions
    cached_actions = []
    pbar = tqdm.tqdm(
        dataset.as_numpy_iterator(),
        total=num_to_cache,
        desc=f"[Rank {rank}] Caching actions",
        disable=(rank != 0),
    )

    for i, rlds_batch in enumerate(pbar):
        if i >= num_to_cache:
            break

        # Extract actions only (skip images entirely)
        actions = rlds_batch["action"]  # (T, action_dim)
        cached_actions.append(actions.copy())

        if (i + 1) % 10000 == 0 and rank == 0:
            print(f"    Cached {i + 1}/{num_to_cache} samples...")

    if rank == 0:
        print(f"[Rank {rank}] Cached {len(cached_actions)} samples")
        print(f"    Memory: ~{len(cached_actions) * 8 * 7 * 4 / 1024 / 1024:.1f} MB")

    return cached_actions


def create_stage1_dataloader(
    cfg,
    is_distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[CachedActionsDataset, DataLoader]:
    """
    Create dataset and dataloader for Stage 1 training.

    Args:
        cfg: Stage1MSRQConfig
        is_distributed: Whether using DDP
        rank: Current process rank
        world_size: Number of processes

    Returns:
        (dataset, dataloader)
    """
    # Choose data source based on config
    data_format = getattr(cfg, 'data_format', 'rlds')
    if data_format == 'lerobot':
        cached_actions = cache_actions_from_lerobot(
            cfg=cfg,
            world_size=world_size,
            rank=rank,
        )
    else:
        cached_actions = cache_actions_from_rlds(
            cfg=cfg,
            world_size=world_size,
            rank=rank,
        )

    # Create dataset
    dataset = CachedActionsDataset(
        cached_actions=cached_actions,
        action_horizon=cfg.action_horizon,
    )

    # Simple collate function
    def actions_collate_fn(batch):
        actions = torch.stack([b['actions'] for b in batch])
        return {'actions': actions}

    # For DDP: each rank already has its own shard, so shuffle locally
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,  # Cached data, no need for workers
        collate_fn=actions_collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    return dataset, dataloader

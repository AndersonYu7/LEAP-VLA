"""
Dataset loader for Latent Action Aligner Stage 2

Custom implementation for InternVL3
"""

import sys
from pathlib import Path
from typing import Dict, List
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from leap.vla.datasets.lerobot import (
    compute_bounds_q99,
    denormalize_bounds_q99 as _shared_denormalize_bounds_q99,
    load_lerobot_frames,
    load_lerobot_meta,
    normalize_bounds_q99 as _shared_normalize_bounds_q99,
)

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class BridgeRLDSDataset(Dataset):
    """
    Custom RLDS dataset for Bridge training with InternVL3.

    InternVL3 processes PIL Images directly in the model.
    So we store raw PIL Images (or paths) and let InternVL3's processor handle them.
    """

    def __init__(
        self,
        data_root_dir: str,
        dataset_name: str,
        action_horizon: int = 8,
        use_wrist_image: bool = True,
        max_samples: int = None,
        world_size: int = 1,
        rank: int = 0,
        image_aug: bool = False,
    ):
        """
        Args:
            data_root_dir: Root directory containing RLDS datasets
            dataset_name: Dataset name
            action_horizon: Number of action timesteps
            use_wrist_image: Whether to include wrist camera
            max_samples: Maximum samples to process (None = all)
            world_size: Number of distributed processes
            rank: Current process rank
        """
        from leap.vla.datasets.rlds.oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
        from leap.vla.datasets.rlds import make_interleaved_dataset
        from leap.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE, NUM_ACTIONS_CHUNK
        import tqdm

        self.action_horizon = action_horizon
        self.use_wrist_image = use_wrist_image
        self.samples = []
        self.dataset_statistics = None
        self.image_aug = image_aug

        # Build image augmentation transform (applied per-sample in __getitem__)
        # Color-only augmentation: cameras are stationary (top) or naturally
        # varied (wrist), so position/scale jitter would create distribution
        # mismatch. Only color is augmented to handle appearance variation
        # across scenes.
        if image_aug:
            from torchvision import transforms
            self.image_transform = transforms.Compose([
                transforms.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.4,
                    hue=0.15,
                ),
            ])
        else:
            self.image_transform = None

        print(f"\n[BridgeRLDSDataset] Processing RLDS for InternVL3...")
        print(f"  Dataset: {dataset_name}")
        print(f"  Image Augmentation: {image_aug}")
        print(f"  Rank: {rank}/{world_size}")

        # Configure RLDS dataset
        if dataset_name in OXE_NAMED_MIXTURES:
            mixture_spec = OXE_NAMED_MIXTURES[dataset_name]
        else:
            mixture_spec = [(dataset_name, 1.0)]

        if "aloha" in dataset_name:
            load_camera_views = ("primary", "left_wrist", "right_wrist")
        else:
            load_camera_views = ("primary", "wrist")

        per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
            data_root_dir,
            mixture_spec,
            load_camera_views=load_camera_views,
            load_depth=False,
            load_proprio=True,
            load_language=True,
            action_proprio_normalization_type=ACTION_PROPRIO_NORMALIZATION_TYPE,
        )

        rlds_config = dict(
            traj_transform_kwargs=dict(
                window_size=1,
                future_action_window_size=NUM_ACTIONS_CHUNK - 1,
                skip_unlabeled=True,
                goal_relabeling_strategy="uniform",
            ),
            frame_transform_kwargs=dict(
                resize_size=(224, 224),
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

        print("[BridgeRLDSDataset] Creating RLDS dataset...")
        dataset, dataset_length, self.dataset_statistics = make_interleaved_dataset(**rlds_config)

        # Apply DDP sharding to RLDS
        if world_size > 1:
            dataset = dataset.shard(num_shards=world_size, index=rank)
            dataset_length = dataset_length // world_size

        num_to_process = min(max_samples, dataset_length) if max_samples else dataset_length
        print(f"  Total samples: {dataset_length:,}")
        print(f"  Samples to process: {num_to_process:,}")

        # Process samples - store as PIL Images (NOT preprocessed tensors)
        pbar = tqdm.tqdm(
            dataset.as_numpy_iterator(),
            total=num_to_process,
            desc=f"  [Rank {rank}] Processing",
        )

        for i, rlds_batch in enumerate(pbar):
            if i >= num_to_process:
                break

            try:
                # Store as PIL Images (InternVL3 will process them)
                img_primary = Image.fromarray(rlds_batch["observation"]["image_primary"][0])
                images = [img_primary]

                # Add wrist image if available
                if use_wrist_image:
                    wrist_key = self._find_wrist_key(rlds_batch["observation"])
                    if wrist_key is not None:
                        img_wrist = Image.fromarray(rlds_batch["observation"][wrist_key][0])
                        images.append(img_wrist)

                # Extract language instruction
                lang = rlds_batch["task"]["language_instruction"]
                if isinstance(lang, bytes):
                    lang = lang.decode()
                task_instruction = lang.lower()

                # Extract actions
                actions = rlds_batch["action"]
                if isinstance(actions, np.ndarray):
                    actions = torch.from_numpy(actions).float()

                # Pad/truncate to action_horizon
                T = action_horizon
                if actions.shape[0] > T:
                    actions = actions[:T]
                elif actions.shape[0] < T:
                    pad_size = T - actions.shape[0]
                    actions = torch.cat([actions, actions[-1:].expand(pad_size, -1)], dim=0)

                # Extract proprio if available
                proprio = None
                if "proprio" in rlds_batch["observation"]:
                    proprio = rlds_batch["observation"]["proprio"]
                    if isinstance(proprio, np.ndarray):
                        proprio = torch.from_numpy(proprio).float()
                    if proprio.dim() > 1:
                        proprio = proprio[0]

                self.samples.append({
                    "images": images,  # List of PIL Images
                    "task_instruction": task_instruction,
                    "actions": actions,
                    "proprio": proprio,
                })

            except Exception as e:
                print(f"\n[WARNING] Failed to process sample {i}: {e}")
                continue

            if (i + 1) % 5000 == 0:
                pbar.set_postfix({"processed": len(self.samples)})

        print(f"\n  ✓ Processed {len(self.samples):,} samples to RAM (rank {rank})")

    def _find_wrist_key(self, observation):
        """Find the wrist image key in observation dict."""
        wrist_patterns = ["image_wrist", "wrist", "left_wrist", "right_wrist"]
        for pattern in wrist_patterns:
            for k in observation.keys():
                if pattern in k.lower():
                    return k
        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        images = sample["images"]  # List of PIL Images

        # Apply image augmentation dynamically (different each epoch)
        if self.image_transform is not None:
            images = [self.image_transform(img) for img in images]

        return {
            "images": images,
            "task_instruction": sample["task_instruction"],
            "actions": sample["actions"],
            "proprio": sample.get("proprio"),
        }


class BridgeLeRobotDataset(Dataset):
    """
    LeRobot format dataset for Bridge training with InternVL3.

    Pre-decodes all video frames to RAM at startup (one-time cost),
    then provides instant random access during training.
    Supports multiple camera views (e.g., top, left, right).
    """

    def __init__(
        self,
        data_root_dir: str,
        camera_views: List[str] = None,
        action_horizon: int = 8,
        max_samples: int = None,
        world_size: int = 1,
        rank: int = 0,
        image_aug: bool = False,
        frame_cache_episodes: int = 32,
        instruction_override: str = None,
    ):
        import pyarrow.parquet as pq
        import pyarrow as pa
        import av
        import json
        import tqdm

        self.action_horizon = action_horizon
        self.data_path = Path(data_root_dir)
        self.instruction_override = instruction_override

        # Color-only augmentation: cameras are stationary (top) or naturally
        # varied (wrist), so position/scale jitter would create distribution
        # mismatch. Only color is augmented to handle appearance variation
        # across scenes.
        if image_aug:
            from torchvision import transforms
            self.image_transform = transforms.Compose([
                transforms.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.4,
                    hue=0.15,
                ),
            ])
        else:
            self.image_transform = None

        # Load metadata (shared LeRobot loader): info.json, task map, episode meta
        info, self.task_map, ep_meta = load_lerobot_meta(self.data_path)

        # Auto-detect camera views from features
        if camera_views is None:
            camera_views = [k for k, v in info["features"].items()
                           if v["dtype"] == "video" and "rgb" in k]
            camera_views.sort()
        self.camera_views = camera_views

        # Load all per-frame parquet shards (shared loader; '*.parquet' covers
        # both file-*.parquet and episode_*.parquet naming)
        df = load_lerobot_frames(self.data_path)

        total_frames = len(df)
        num_episodes = df['episode_index'].nunique()

        if rank == 0:
            print(f"\n[BridgeLeRobotDataset] Loading LeRobot dataset (preload mode)...")
            print(f"  Path: {data_root_dir}")
            print(f"  Camera views: {camera_views}")
            print(f"  Total frames: {total_frames}, Episodes: {num_episodes}")
            print(f"  Action dim: {len(df['action'].iloc[0])}")
            print(f"  Tasks: {self.task_map}")
            print(f"  Image Aug: {image_aug}")

        # ===== DDP episode sharding (determine BEFORE decoding) =====
        all_episodes = sorted(df['episode_index'].unique())
        if world_size > 1:
            my_episodes = set(all_episodes[rank::world_size])
        else:
            my_episodes = set(all_episodes)

        if rank == 0:
            print(f"  Episodes per rank: ~{len(my_episodes)}")

        # ===== Pre-decode video frames to RAM (only this rank's episodes) =====
        all_frames = {}  # {cam_key: {ep_idx: [PIL images]}}

        for cam_key in camera_views:
            all_frames[cam_key] = {}
            chunk_col = f"videos/{cam_key}/chunk_index"
            file_col = f"videos/{cam_key}/file_index"
            from_ts_col = f"videos/{cam_key}/from_timestamp"
            to_ts_col = f"videos/{cam_key}/to_timestamp"

            # Group episodes by video file to decode each file only once
            ep_meta_sorted = ep_meta.sort_values(from_ts_col)
            video_groups = ep_meta_sorted.groupby([chunk_col, file_col])

            for (chunk_idx, file_idx), group in tqdm.tqdm(
                video_groups, desc=f"  [Rank {rank}] Decoding {cam_key}",
                disable=(rank != 0)
            ):
                # Filter: only episodes belonging to this rank
                my_group = group[group.index.isin(my_episodes)]
                if len(my_group) == 0:
                    continue

                video_path = self.data_path / "videos" / cam_key / f"chunk-{int(chunk_idx):03d}" / f"file-{int(file_idx):03d}.mp4"
                if not video_path.exists():
                    continue

                # Build episode boundaries (only this rank's episodes)
                ep_boundaries = []
                for ep_idx_val, ep_row in my_group.iterrows():
                    ep_boundaries.append({
                        "ep_idx": ep_idx_val,
                        "from_ts": float(ep_row[from_ts_col]),
                        "to_ts": float(ep_row[to_ts_col]),
                        "length": int(ep_row["length"]),
                        "frames": [],
                    })
                ep_boundaries.sort(key=lambda x: x["from_ts"])

                # Decode video file sequentially, only store this rank's episodes
                container = av.open(str(video_path))
                stream = container.streams.video[0]
                fps = float(stream.average_rate)

                ep_ptr = 0
                for frame in container.decode(video=0):
                    if frame.pts is None:
                        continue
                    frame_ts = float(frame.pts * stream.time_base)

                    # Advance episode pointer if past current episode
                    while ep_ptr < len(ep_boundaries) and frame_ts > ep_boundaries[ep_ptr]["to_ts"] + 0.5 / fps:
                        ep_ptr += 1
                    if ep_ptr >= len(ep_boundaries):
                        break

                    ep = ep_boundaries[ep_ptr]
                    if frame_ts >= ep["from_ts"] - 0.5 / fps and len(ep["frames"]) < ep["length"]:
                        img = Image.fromarray(frame.to_ndarray(format='rgb24')).resize((224, 224))
                        ep["frames"].append(img)

                container.close()

                # Store decoded frames
                for ep in ep_boundaries:
                    if len(ep["frames"]) > 0:
                        all_frames[cam_key][ep["ep_idx"]] = ep["frames"]

        self.all_frames = all_frames

        if rank == 0:
            total_cached = sum(
                sum(len(frames) for frames in cam_dict.values())
                for cam_dict in all_frames.values()
            )
            mem_gb = total_cached * 224 * 224 * 3 / 1024**3
            print(f"  Pre-decoded {total_cached} frames to RAM (~{mem_gb:.1f} GB)")

        # ===== Compute normalization statistics (BOUNDS_Q99) from all per-frame data =====
        my_df = df[df['episode_index'].isin(my_episodes)]
        all_actions_raw = np.stack(my_df['action'].values)       # (N_frames, action_dim)
        all_proprios_raw = np.stack(my_df['observation.state'].values)  # (N_frames, state_dim)

        action_q01, action_q99 = compute_bounds_q99(all_actions_raw)
        proprio_q01, proprio_q99 = compute_bounds_q99(all_proprios_raw)

        self._action_q01 = action_q01
        self._action_q99 = action_q99
        self._proprio_q01 = proprio_q01
        self._proprio_q99 = proprio_q99

        if rank == 0:
            print(f"  Action q01: {action_q01}")
            print(f"  Action q99: {action_q99}")

        # ===== Build sample metadata (with normalization) =====
        self.samples = []

        for ep_idx in sorted(my_episodes):
            # Skip episodes that weren't decoded
            has_all_cams = all(ep_idx in all_frames[cam] for cam in camera_views)
            if not has_all_cams:
                continue

            ep_df = df[df['episode_index'] == ep_idx].sort_values('frame_index')
            actions_all = np.stack(ep_df['action'].values)
            states_all = np.stack(ep_df['observation.state'].values)
            task_idx = int(ep_df['task_index'].iloc[0])
            if self.instruction_override is not None:
                task_desc = self.instruction_override
            else:
                task_desc = self.task_map.get(task_idx, f"task_{task_idx}")
            num_frames = len(ep_df)

            # Normalize actions and proprio: 2*(x-q01)/(q99-q01) - 1, clipped to [-1,1]
            actions_norm = self._normalize_bounds_q99(actions_all, action_q01, action_q99)
            states_norm = self._normalize_bounds_q99(states_all, proprio_q01, proprio_q99)

            for t in range(num_frames):
                end = min(t + action_horizon, num_frames)
                action_chunk = actions_norm[t:end]
                if len(action_chunk) < action_horizon:
                    pad_size = action_horizon - len(action_chunk)
                    action_chunk = np.concatenate(
                        [action_chunk, np.tile(action_chunk[-1:], (pad_size, 1))], axis=0)

                self.samples.append({
                    "ep_idx": int(ep_idx),
                    "frame_idx": t,
                    "task_instruction": task_desc,
                    "actions": torch.from_numpy(action_chunk).float(),
                    "proprio": torch.from_numpy(states_norm[t]).float(),
                })

                if max_samples and len(self.samples) >= max_samples:
                    break
            if max_samples and len(self.samples) >= max_samples:
                break

        # ===== Store dataset statistics for checkpoint saving =====
        dataset_name = Path(data_root_dir).name
        self.dataset_statistics = {
            dataset_name: {
                "action": {
                    "mean": all_actions_raw.mean(axis=0),
                    "std": all_actions_raw.std(axis=0),
                    "min": all_actions_raw.min(axis=0),
                    "max": all_actions_raw.max(axis=0),
                    "q01": action_q01,
                    "q99": action_q99,
                },
                "proprio": {
                    "mean": all_proprios_raw.mean(axis=0),
                    "std": all_proprios_raw.std(axis=0),
                    "min": all_proprios_raw.min(axis=0),
                    "max": all_proprios_raw.max(axis=0),
                    "q01": proprio_q01,
                    "q99": proprio_q99,
                },
                "num_transitions": len(self.samples),
                "num_trajectories": len(my_episodes),
            }
        }

        if rank == 0:
            print(f"  Built {len(self.samples):,} samples (rank {rank})")
            print(f"  Dataset statistics computed for '{dataset_name}'")
            print(f"  Normalization: BOUNDS_Q99 (actions & proprio -> [-1, 1])")

    @staticmethod
    def _normalize_bounds_q99(x, q01, q99):
        """Normalize to [-1, 1] using q01/q99 bounds (shared BOUNDS_Q99 helper)."""
        return _shared_normalize_bounds_q99(x, q01, q99)

    @staticmethod
    def denormalize_bounds_q99(x, q01, q99):
        """Inverse of _normalize_bounds_q99: [-1, 1] -> original scale (shared helper)."""
        return _shared_denormalize_bounds_q99(x, q01, q99)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        ep_idx = sample["ep_idx"]
        frame_idx = sample["frame_idx"]

        # Direct RAM access — no video decoding needed
        images = []
        for cam_key in self.camera_views:
            ep_frames = self.all_frames[cam_key][ep_idx]
            if frame_idx < len(ep_frames):
                images.append(ep_frames[frame_idx])
            else:
                images.append(ep_frames[-1])

        if self.image_transform is not None:
            images = [self.image_transform(img) for img in images]

        return {
            "images": images,
            "task_instruction": sample["task_instruction"],
            "actions": sample["actions"],
            "proprio": sample["proprio"],
        }


class BridgeLeRobotMultiDataset(Dataset):
    """
    Wrapper around multiple BridgeLeRobotDataset instances, one per LeRobot
    subset directory. Each subset is loaded with its own instruction override
    and concatenated for unified training.

    Use case: several subsets share the same generic task instruction. To
    enable language conditioning per subset, pass N paths plus N distinct
    instructions; this class loads them all, recomputes
    combined dataset_statistics over all subsets, and exposes one Dataset
    interface that yields samples drawn from all subsets.

    Args mirror BridgeLeRobotDataset, but accept lists:
        data_roots: List[str] of LeRobot subset directories
        instructions: List[str] of per-subset instruction strings
                      (must match data_roots length)
    """

    def __init__(
        self,
        data_roots: List[str],
        instructions: List[str],
        camera_views: List[str] = None,
        action_horizon: int = 8,
        max_samples: int = None,
        world_size: int = 1,
        rank: int = 0,
        image_aug: bool = False,
    ):
        assert len(data_roots) == len(instructions), \
            f"data_roots ({len(data_roots)}) must match instructions ({len(instructions)})"
        assert len(data_roots) > 0

        self.action_horizon = action_horizon
        self.camera_views = camera_views

        if rank == 0:
            print(f"\n[BridgeLeRobotMultiDataset] Loading {len(data_roots)} subsets:")
            for r, instr in zip(data_roots, instructions):
                print(f"    {Path(r).name}  ->  \"{instr}\"")

        # Build individual sub-datasets
        self.sub_datasets = []
        for i, (root, instr) in enumerate(zip(data_roots, instructions)):
            if rank == 0:
                print(f"\n  === Subset {i + 1}/{len(data_roots)}: {Path(root).name} ===")
            ds = BridgeLeRobotDataset(
                data_root_dir=root,
                camera_views=camera_views,
                action_horizon=action_horizon,
                max_samples=None,  # apply max_samples after merging
                world_size=world_size,
                rank=rank,
                image_aug=image_aug,
                instruction_override=instr,
            )
            self.sub_datasets.append(ds)

        # Auto-detect camera views from the first sub-dataset if not given
        if self.camera_views is None:
            self.camera_views = self.sub_datasets[0].camera_views

        # Build a flat sample index: list of (sub_dataset_idx, sample_idx)
        self.index = []
        for sd_idx, sd in enumerate(self.sub_datasets):
            for s_idx in range(len(sd)):
                self.index.append((sd_idx, s_idx))

        if max_samples is not None and len(self.index) > max_samples:
            self.index = self.index[:max_samples]

        # ===== Combine dataset statistics across subsets =====
        # Each sub-dataset already normalized its own actions/proprio with
        # its own q01/q99 (per-subset). For the saved checkpoint stats we
        # take the min/max across subsets for q01/q99/min/max, and average
        # for mean/std. Note: the actual normalization applied at training
        # time is per-subset, since each sub-dataset stores its already-
        # normalized samples.
        all_action_q01 = []
        all_action_q99 = []
        all_proprio_q01 = []
        all_proprio_q99 = []
        all_action_means = []
        all_action_stds = []
        all_action_mins = []
        all_action_maxs = []
        all_proprio_means = []
        all_proprio_stds = []
        all_proprio_mins = []
        all_proprio_maxs = []
        total_transitions = 0
        total_trajectories = 0

        for sd in self.sub_datasets:
            ds_name = list(sd.dataset_statistics.keys())[0]
            stats = sd.dataset_statistics[ds_name]
            all_action_q01.append(np.asarray(stats["action"]["q01"]))
            all_action_q99.append(np.asarray(stats["action"]["q99"]))
            all_proprio_q01.append(np.asarray(stats["proprio"]["q01"]))
            all_proprio_q99.append(np.asarray(stats["proprio"]["q99"]))
            all_action_means.append(np.asarray(stats["action"]["mean"]))
            all_action_stds.append(np.asarray(stats["action"]["std"]))
            all_action_mins.append(np.asarray(stats["action"]["min"]))
            all_action_maxs.append(np.asarray(stats["action"]["max"]))
            all_proprio_means.append(np.asarray(stats["proprio"]["mean"]))
            all_proprio_stds.append(np.asarray(stats["proprio"]["std"]))
            all_proprio_mins.append(np.asarray(stats["proprio"]["min"]))
            all_proprio_maxs.append(np.asarray(stats["proprio"]["max"]))
            total_transitions += stats["num_transitions"]
            total_trajectories += stats["num_trajectories"]

        combined_name = "+".join(Path(r).name for r in data_roots)
        self.dataset_statistics = {
            combined_name: {
                "action": {
                    "mean": np.mean(all_action_means, axis=0),
                    "std": np.mean(all_action_stds, axis=0),
                    "min": np.min(all_action_mins, axis=0),
                    "max": np.max(all_action_maxs, axis=0),
                    "q01": np.min(all_action_q01, axis=0),
                    "q99": np.max(all_action_q99, axis=0),
                },
                "proprio": {
                    "mean": np.mean(all_proprio_means, axis=0),
                    "std": np.mean(all_proprio_stds, axis=0),
                    "min": np.min(all_proprio_mins, axis=0),
                    "max": np.max(all_proprio_maxs, axis=0),
                    "q01": np.min(all_proprio_q01, axis=0),
                    "q99": np.max(all_proprio_q99, axis=0),
                },
                "num_transitions": total_transitions,
                "num_trajectories": total_trajectories,
            }
        }

        if rank == 0:
            print(f"\n[BridgeLeRobotMultiDataset] Total samples: {len(self.index):,}")
            print(f"  Combined transitions: {total_transitions:,}")
            print(f"  Combined trajectories: {total_trajectories}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        sd_idx, s_idx = self.index[idx]
        return self.sub_datasets[sd_idx][s_idx]


def bridge_collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate function for Bridge training with InternVL3.

    Images are not preprocessed here (InternVL3 handles them in the model).
    We just batch them and let the training loop handle InternVL3 processing.

    Args:
        batch: List of samples from dataset

    Returns:
        Batched dictionary
    """
    # Images: keep as list of lists (will be processed by InternVL3)
    images = [sample["images"] for sample in batch]

    # Task instructions: list of strings
    task_instructions = [sample["task_instruction"] for sample in batch]

    # Actions: stack into tensor
    actions = torch.stack([sample["actions"] for sample in batch], dim=0)

    # Proprio: stack if available, else create zeros
    if batch[0].get("proprio") is not None:
        proprio = torch.stack([sample["proprio"] for sample in batch], dim=0)
    else:
        # Create dummy proprio
        proprio = torch.zeros(len(batch), 8)

    return {
        "images": images,  # List[List[PIL.Image]]
        "task_instruction": task_instructions,  # List[str]
        "actions": actions,  # (B, T, action_dim)
        "proprio": proprio,  # (B, proprio_dim)
    }


def create_bridge_dataloader(
    cfg,
    image_transform=None,  # Not used for InternVL3
    is_distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
):
    """
    Create dataloader for Bridge Stage 2 training.

    Note: For InternVL3, we don't use image_transform here.
    Images are processed directly by InternVL3's processor in the training loop.

    Supports data loading modes:
    - "direct": Process RLDS to RAM at startup (RECOMMENDED)
    - "rlds": Stream from RLDS (not implemented yet)
    - "cache": Not supported (incompatible with the InternVL3 input format)

    Args:
        cfg: Stage2BridgeConfig
        image_transform: Ignored (InternVL3 handles preprocessing)
        is_distributed: Whether using DDP
        rank: Current process rank
        world_size: Total number of processes

    Returns:
        dataset: Dataset object
        dataloader: DataLoader object
    """
    data_format = getattr(cfg, 'data_format', 'rlds')
    data_mode = cfg.stage2_data_mode
    effective_world_size = world_size if is_distributed else 1
    effective_rank = rank if is_distributed else 0

    print(f"\n[Dataloader] Bridge Stage 2 data format: {data_format}, mode: {data_mode}")

    # ===== LeRobot Format =====
    if data_format == 'lerobot':
        camera_views = getattr(cfg, 'camera_views', None)
        data_roots = getattr(cfg, 'data_roots', None)
        instructions = getattr(cfg, 'instructions', None)

        if data_roots and instructions:
            # Multi-subset mode: load N subsets, each with its own instruction
            dataset = BridgeLeRobotMultiDataset(
                data_roots=data_roots,
                instructions=instructions,
                camera_views=camera_views,
                action_horizon=cfg.action_horizon,
                max_samples=None,
                world_size=effective_world_size,
                rank=effective_rank,
                image_aug=getattr(cfg, "image_aug", False),
            )
        else:
            # Single-subset mode (legacy)
            dataset = BridgeLeRobotDataset(
                data_root_dir=cfg.data_root_dir,
                camera_views=camera_views,
                action_horizon=cfg.action_horizon,
                max_samples=None,
                world_size=effective_world_size,
                rank=effective_rank,
                image_aug=getattr(cfg, "image_aug", False),
            )

        dataloader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            collate_fn=bridge_collate_fn,
            shuffle=True,
            num_workers=0,  # All frames pre-loaded in RAM
            pin_memory=True,
            drop_last=True,
        )
        print(f"  Dataset size: {len(dataset):,} samples")

    # ===== RLDS Format =====
    else:
        # Check if cache mode is requested
        if data_mode == "cache":
            print(f"[WARNING] Cache mode is not supported for Bridge (incompatible with the InternVL3 input format).")
            print(f"[WARNING] Falling back to 'direct' mode.")
            data_mode = "direct"

        if data_mode == "direct":
            dataset = BridgeRLDSDataset(
                data_root_dir=cfg.data_root_dir,
                dataset_name=cfg.dataset_name,
                action_horizon=cfg.action_horizon,
                use_wrist_image=(cfg.num_images_in_input > 1),
                max_samples=None,
                world_size=effective_world_size,
                rank=effective_rank,
                image_aug=getattr(cfg, "image_aug", False),
            )

            dataloader = DataLoader(
                dataset,
                batch_size=cfg.batch_size,
                collate_fn=bridge_collate_fn,
                shuffle=True,
                num_workers=0,
                pin_memory=True,
                drop_last=True,
            )
            print(f"  Dataset size: {len(dataset):,} samples")
            print(f"  Shuffle: enabled (data in RAM)")

        elif data_mode == "rlds":
            raise NotImplementedError(
                "RLDS streaming mode is not yet implemented for Bridge. "
                "Please use 'direct' mode instead."
            )

        else:
            raise ValueError(f"Invalid data mode: {data_mode}. Use 'direct' for Bridge training.")

    return dataset, dataloader

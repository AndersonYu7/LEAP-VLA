"""Shared LeRobot (v2) loading + BOUNDS_Q99 normalization helpers.

Symmetric counterpart to ``leap.vla.datasets.rlds``: ``rlds`` is the shared
TFDS/OXE pipeline, ``lerobot`` is the shared parquet/normalization layer. Both
training stages build their stage-specific Dataset classes on top of these.
"""

from .utils import (
    DEFAULT_PARQUET_GLOB,
    compute_bounds_q99,
    denormalize_bounds_q99,
    load_lerobot_frames,
    load_lerobot_meta,
    normalize_bounds_q99,
)

__all__ = [
    "DEFAULT_PARQUET_GLOB",
    "compute_bounds_q99",
    "normalize_bounds_q99",
    "denormalize_bounds_q99",
    "load_lerobot_frames",
    "load_lerobot_meta",
]

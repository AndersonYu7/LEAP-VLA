"""
Shared LeRobot (v2) loading + normalization helpers.

These are the format-level primitives common to both training stages:
  - Stage-1 (``stage1_msrq``) reads *actions only* and chunks them.
  - Stage-2 (``stage2_bridge``) reads images + language + actions + proprio.

The per-stage Dataset classes stay in their own packages (their fields differ);
only the parquet I/O and BOUNDS_Q99 normalization are unified here so the two
stages cannot drift apart.

BOUNDS_Q99 normalization (matches the RLDS ``bounds_q99`` convention):
    norm = clip( 2 * (x - q01) / (q99 - q01) - 1,  -1, 1 )
with constant dims (q01 == q99) mapped to 0.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# Default parquet glob. ``*.parquet`` matches both LeRobot's ``file-*.parquet``
# and the ``episode_*.parquet`` naming some exporters use, so a single pattern
# works across datasets (Stage-2 historically hard-coded ``file-*`` and silently
# missed ``episode_*`` datasets — this default fixes that).
DEFAULT_PARQUET_GLOB = "data/chunk-*/*.parquet"


def compute_bounds_q99(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-dimension 1st/99th percentiles over all rows.

    Args:
        values: (N, D) array (e.g. all actions or all proprio across the dataset).

    Returns:
        (q01, q99), each shape (D,).
    """
    values = np.asarray(values)
    q01 = np.percentile(values, 1, axis=0)
    q99 = np.percentile(values, 99, axis=0)
    return q01, q99


def normalize_bounds_q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """Normalize to [-1, 1] using q01/q99 bounds; constant dims -> 0; clipped."""
    range_ = q99 - q01 + 1e-8
    normalized = 2.0 * (x - q01) / range_ - 1.0
    constant_mask = (q99 - q01) < 1e-8
    normalized[..., constant_mask] = 0.0
    return np.clip(normalized, -1.0, 1.0)


def denormalize_bounds_q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_bounds_q99`: [-1, 1] -> original scale."""
    range_ = q99 - q01
    return (x + 1.0) / 2.0 * range_ + q01


def load_lerobot_frames(root, glob: str = DEFAULT_PARQUET_GLOB):
    """Load and concatenate all LeRobot per-frame parquet shards into one DataFrame.

    Args:
        root: dataset root directory (the dir containing ``data/`` and ``meta/``).
        glob: parquet glob relative to ``root`` (default covers file-*/episode-* naming).

    Returns:
        pandas.DataFrame of all frames (columns include ``action``, ``episode_index``,
        ``frame_index``, ...).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    files = sorted(root.glob(glob))
    assert len(files) > 0, f"No parquet files found under {root}/{glob}"
    table = pa.concat_tables([pq.read_table(str(f)) for f in files])
    return table.to_pandas()


def load_lerobot_meta(root):
    """Load LeRobot ``meta/`` sidecar info (used by the Stage-2 image pipeline).

    Args:
        root: dataset root directory.

    Returns:
        (info, task_map, ep_meta):
          - info: parsed ``meta/info.json`` dict (features, fps, ...).
          - task_map: {task_index (int): task description (str)}.
          - ep_meta: DataFrame indexed by ``episode_index`` (video timestamps etc.),
            or None if no ``meta/episodes`` shards exist.
    """
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    meta = Path(root) / "meta"
    with open(meta / "info.json") as f:
        info = json.load(f)

    tasks_path = meta / "tasks.parquet"
    if tasks_path.exists():
        tasks_df = pq.read_table(str(tasks_path)).to_pandas()
        task_map = {int(row.task_index): str(row.Index) for row in tasks_df.itertuples()}
    else:
        task_map = {0: "manipulation task"}

    ep_meta_files = sorted((meta / "episodes").rglob("*.parquet"))
    if ep_meta_files:
        ep_meta = pa.concat_tables([pq.read_table(str(f)) for f in ep_meta_files]).to_pandas()
        ep_meta = ep_meta.set_index("episode_index")
    else:
        ep_meta = None

    return info, task_map, ep_meta

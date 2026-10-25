# LIBERO

Success rate on the four LIBERO suites (Spatial, Object, Goal, Long), 50 trials per task.

## 1. Environment

```bash
conda create -n leap_libero python=3.10 -y && conda activate leap_libero

# from the LEAP-VLA repo root
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
git -C LIBERO checkout 8f1084e
bash install.sh libero          # PyTorch + LEAP-VLA + LIBERO + simulator deps
```

LIBERO keeps its paths in `$LIBERO_CONFIG_PATH/config.yaml` (default `~/.libero`), which is created on
first import and shared with LIBERO-plus. Give each simulator its own config directory:

```bash
export LIBERO_CONFIG_PATH=~/.libero        # LIBERO-plus uses e.g. ~/.libero_plus (see LIBERO_PLUS.md)
```

On the first import, LIBERO asks whether to use a custom dataset folder (answer `N`); run it once
interactively, e.g. `python -c "import libero.libero"`, before launching batch jobs.

## 2. Data (for training)

[openvla/modified_libero_rlds](https://huggingface.co/datasets/openvla/modified_libero_rlds) —
`libero_{spatial,object,goal,10}_no_noops` in RLDS format. Pass the folder with `--data_root_dir`
(see the main README for Stage-1 / Stage-2 training).

## 3. Evaluation

Pretrained checkpoints: [README → 🤗 Checkpoints](../README.md#-checkpoints).

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 \
python experiments/robot/libero/run_libero_eval_bridge_stage2.py \
    --bridge_checkpoint checkpoints/libero_spatial/bridge \
    --stage1_checkpoint checkpoints/libero_spatial/stage1/best.pt \
    --task_suite_name libero_spatial \
    --num_trials_per_task 50 --center_crop false
```

- `--task_suite_name`: `libero_spatial`, `libero_object`, `libero_goal` or `libero_10` (Long).
  Use the checkpoint of that suite (`checkpoints/<suite>/`).
- `--center_crop false` (the default) matches every reported result.
- `MUJOCO_GL=egl` renders headless. When `CUDA_VISIBLE_DEVICES` is set, robosuite requires
  `MUJOCO_EGL_DEVICE_ID` to be one of those device ids.
- Outputs: per-episode log `experiments/logs/EVAL-<suite>-bridge-stage2-<time>.txt` and rollout videos
  under `rollouts/<save_version>/<date>/` (`--save_version` sets the folder name).

## 4. Results (success rate, %)

| Model | Params (B) | Robot PT | Spatial | Object | Goal | Long | Avg |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| OpenVLA | 7 | ✓ | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 |
| UniVLA | 7 | ✓ | 96.5 | 96.8 | 95.6 | 92.0 | 95.2 |
| UD-VLA | 8.5 | △ | 94.1 | 95.7 | 91.2 | 89.6 | 92.7 |
| SpatialVLA | 4 | ✓ | 88.2 | 89.9 | 78.6 | 55.5 | 78.1 |
| π₀ | 3 | ✓ | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 |
| π₀-FAST | 3 | ✓ | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 |
| Fast-ThinkAct | 3 | ✓ | 92.0 | 97.2 | 90.2 | 79.4 | 89.7 |
| **LEAP-VLA (Ours)** | **1.0** | ✗ | **98.4** | **99.4** | **97.6** | **93.6\*** | **97.3\*** |

\* Updated result from a newer LIBERO-Long checkpoint; the ECCV 2026 paper reports Long 93.0 and Avg 97.1.
Robot PT: ✓ = large-scale robot data, △ = additional non-robot data, ✗ = VLM backbone only.

Per-episode logs: [`results/LIBERO`](../results/LIBERO).

<table>
<tr>
<td align="center"><img src="../assets/demos/libero_spatial.gif" width="200"><br><b>Spatial</b></td>
<td align="center"><img src="../assets/demos/libero_object.gif" width="200"><br><b>Object</b></td>
<td align="center"><img src="../assets/demos/libero_goal.gif" width="200"><br><b>Goal</b></td>
<td align="center"><img src="../assets/demos/libero_long.gif" width="200"><br><b>Long</b></td>
</tr>
</table>

- **Spatial**: pick up the black bowl between the plate and the ramekin and place it on the plate
- **Object**: pick up the alphabet soup and place it in the basket
- **Goal**: open the middle drawer of the cabinet
- **Long**: put both the alphabet soup and the tomato sauce in the basket

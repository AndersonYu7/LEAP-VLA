# LIBERO-plus

Robustness of the LIBERO policies under seven perturbation dimensions
([LIBERO-plus](https://github.com/sylvestf/LIBERO-plus)): 10,030 perturbed tasks over the four suites,
one trial per task. No retraining — the LIBERO checkpoints are evaluated as is.

## 1. Environment

LIBERO-plus installs the same `libero` Python package as LIBERO, so it needs its own environment.

```bash
conda create -n leap_libero_plus python=3.10 -y && conda activate leap_libero_plus

# from the LEAP-VLA repo root
git clone https://github.com/sylvestf/LIBERO-plus.git
git -C LIBERO-plus checkout 4976dc3
bash install.sh libero_plus     # PyTorch + LEAP-VLA + LIBERO-plus + simulator deps
```

- Assets: download `assets.zip` from [Sylvest/LIBERO-plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main)
  and unzip it into `LIBERO-plus/libero/libero/` (→ `LIBERO-plus/libero/libero/assets/`).
- `Wand` needs ImageMagick (`libmagickwand-dev` on Ubuntu).
- Keep a config separate from LIBERO so `libero` resolves to the LIBERO-plus paths:

  ```bash
  export LIBERO_CONFIG_PATH=~/.libero_plus
  ```
- On the first import, LIBERO asks whether to use a custom dataset folder (answer `N`); run it once
  interactively, e.g. `python -c "import libero.libero"`, before launching batch jobs.

## 2. Evaluation

Same evaluation script as LIBERO, one trial per task:

Pretrained checkpoints: [README → 🤗 Checkpoints](../README.md#-checkpoints).

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 \
python experiments/robot/libero/run_libero_eval_bridge_stage2.py \
    --bridge_checkpoint checkpoints/libero_spatial/bridge \
    --stage1_checkpoint checkpoints/libero_spatial/stage1/best.pt \
    --task_suite_name libero_spatial \
    --num_trials_per_task 1 --center_crop false
```

Run all four suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`; ~2.4–2.6K tasks each),
then summarize by suite, perturbation category and difficulty level:

```bash
python experiments/robot/libero/libero_plus_analysis.py \
    --classification LIBERO-plus/libero/libero/benchmark/task_classification.json \
    --logs experiments/logs/EVAL-libero_*.txt
```

The per-category numbers follow the LIBERO-plus official **weighted mean**: successes / tasks pooled over
all four suites (not the mean of per-suite rates). `Total` is the same pooled rate over all 10,030 tasks.

## 3. Results (success rate, %)

| Model | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **LEAP-VLA (Ours)** | 60.3 | 59.1 | 87.4 | 96.6 | 95.4 | 81.1 | 79.0 | 78.3 |

| Suite | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Spatial | 90.4 | 76.9 | 92.8 | 98.6 | 99.6 | 92.3 | 95.6 | 91.9 |
| Object | 41.4 | 54.8 | 96.6 | 98.0 | 98.4 | 69.7 | 73.4 | 73.4 |
| Goal | 72.3 | 50.4 | 76.6 | 96.4 | 93.6 | 89.2 | 63.8 | 75.5 |
| Long | 39.4 | 56.7 | 84.9 | 93.1 | 91.0 | 76.4 | 86.2 | 73.2 |

Per-task logs for each suite and a per-task breakdown (original task × perturbation, plus the pooled
means): [`results/LIBERO-plus`](../results/LIBERO-plus).

<table>
<tr>
<td align="center"><img src="../assets/demos/libero_plus_camera.gif" width="180"><br><b>Camera</b></td>
<td align="center"><img src="../assets/demos/libero_plus_robot.gif" width="180"><br><b>Robot</b></td>
<td align="center"><img src="../assets/demos/libero_plus_language.gif" width="180"><br><b>Language</b></td>
<td align="center"><img src="../assets/demos/libero_plus_light.gif" width="180"><br><b>Light</b></td>
</tr>
<tr>
<td align="center"><img src="../assets/demos/libero_plus_background.gif" width="180"><br><b>Background</b></td>
<td align="center"><img src="../assets/demos/libero_plus_noise.gif" width="180"><br><b>Noise</b></td>
<td align="center"><img src="../assets/demos/libero_plus_layout.gif" width="180"><br><b>Layout</b></td>
</tr>
</table>

- **Camera** (Spatial): pick up the black bowl next to the ramekin and place it on the plate — shifted viewpoint
- **Robot** (Goal): put the bowl on the stove — perturbed initial arm pose
- **Language** (Object): *grasp the alphabet soup and set it in the basket* — paraphrased instruction
- **Light** (Long): turn on the stove and put the moka pot on it — changed lighting
- **Background** (Object): pick up the bbq sauce and place it in the basket — new table texture
- **Noise** (Spatial): pick up the black bowl next to the ramekin and place it on the plate — image noise / blur
- **Layout** (Goal): open the middle drawer of the cabinet — moved scene layout

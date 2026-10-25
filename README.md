<div align="center">

# 🐸 LEAP-VLA

### Latent-Enhanced Action Prototyping via Continuous Residual Latent Spaces for Vision-Language-Action Models

**Bo-Yun Yu**<sup>1</sup> · **Kuan-Chuan Peng**<sup>2</sup> · **Jun-Wei Hsieh**<sup>1,✉</sup>

<sup>1</sup> College of Artificial Intelligence, National Yang Ming Chiao Tung University, Taiwan<br>
<sup>2</sup> Mitsubishi Electric Research Laboratories (MERL), USA<br>
<sup>✉</sup> Corresponding author: `jwhsieh@nycu.edu.tw`

<p>
  <a href="https://eccv.ecva.net/virtual/2026/poster/3297"><img src="https://img.shields.io/badge/ECCV-2026-1f6feb?style=for-the-badge" alt="ECCV 2026"></a>
  <a href="https://eccv.ecva.net/virtual/2026/poster/3297"><img src="https://img.shields.io/badge/Paper-Poster-b31b1b?style=for-the-badge" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License"></a>
  <a href="https://huggingface.co/Boyun7/LEAP-VLA"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoints-Hugging%20Face-ffd21e?style=for-the-badge" alt="Checkpoints"></a>
  <br>
  <img src="https://img.shields.io/badge/Python-3.10-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.5.1">
</p>

**Don't regress raw actions — *leap* into a structured action latent space.**

[**Paper**](https://eccv.ecva.net/virtual/2026/poster/3297) ·
[**Checkpoints**](#-checkpoints) ·
[**Quick start**](#-quick-start) ·
[**Benchmarks**](#-benchmarks) ·
[**Results**](#-results) ·
[**Citation**](#-citation)

<table>
<tr>
<td align="center"><b>97.3%</b><br><sub>LIBERO avg success</sub></td>
<td align="center"><b>4.28</b><br><sub>CALVIN ABC→D avg len</sub></td>
<td align="center"><b>78.3%</b><br><sub>LIBERO-plus total</sub></td>
<td align="center"><b>94 Hz</b><br><sub>single RTX 3090 Ti</sub></td>
<td align="center"><b>1.0 B</b><br><sub>params, no robot pre-training</sub></td>
</tr>
</table>

</div>

<p align="center">
  <img src="assets/overview.png" width="85%" alt="LEAP-VLA overview">
</p>
<p align="center"><em>
  <b>Overview of LEAP-VLA.</b> Stage 1 learns an action latent space via MSRQ, where prototypes organize it
  into a coarse-to-fine structure. Stage 2 trains the Aligner to predict within the frozen latent space
  conditioned on vision, language, and proprioception.
</em></p>

---

## 🌟 Table of Contents

| Get started | Train | Evaluate | More |
|---|---|---|---|
| [🛠️ Installation](#️-installation) | [📦 Data](#-data) | [🧪 Benchmarks](#-benchmarks) | [🧠 Method](#-method) |
| [🤗 Checkpoints](#-checkpoints) | [🚀 Usage](#-usage) | [📊 Results](#-results) | [🗂️ Repository layout](#️-repository-layout) |
| [⚡ Quick start](#-quick-start) | | | [📝 Citation](#-citation) |

## 🧠 Method

LEAP-VLA **decouples action structure learning from multimodal grounding**.

### Stage 1 — Action structure learning via MSRQ

<p align="center">
  <img src="assets/stage1_msrq.png" width="95%" alt="Stage 1: MSRQ">
</p>

Using **action data only** (no vision or language), a BiCT (bidirectional CNN–Transformer)
encoder maps an action chunk to `z_e`, and **Multi-level Soft Residual Quantization (MSRQ)** turns it into
a structured latent `z_q`:

- **L = 4** residual levels, each with **K = 256** learnable prototypes of dimension **32**.
- At each level, a soft assignment `softmax(−‖r − P‖² / τ)` over prototypes (learnable τ and scale)
  quantizes the residual; the next level refines what is left — coarse to fine.
- Trained with L1 reconstruction + entropy regularization. Only the **prototypes and decoder** are kept;
  the encoder is discarded.

Stage-1 reconstruction results against 11 quantizers on all five benchmarks: [docs/STAGE1.md](docs/STAGE1.md).

### Stage 2 — Aligning the VLM to the action latent space

With the latent space frozen, a **Latent Action Aligner** extracts multi-layer visual and textual features
from InternVL3-1B (LoRA rank 32), fuses them with proprioception through self / visual /
language-proprio channels, and a **Prototype-Aware Output Head** predicts `ẑ_q` by soft selection over the
frozen Stage-1 prototypes. The frozen Stage-1 decoder maps `ẑ_q` to an 8-step action chunk.

<details>
<summary><b>Tensor-level view & key dimensions</b></summary>

```
Stage 1  (action autoencoder + quantizer)
   actions (B, T=8, action_dim)
        │  ActionEncoder (1D-CNN + Transformer)
        ▼
   z_e (B, 8, 32) ──► MSRQ (4 levels × 256 prototypes) ──► z_q (B, 8, 32)
        │  ActionDecoder (Transformer + 1D-CNN)
        ▼
   actions_hat            loss = L1(recon) + entropy regularization

Stage 2  (vision-language → latent aligner)
   image(s) + instruction
        │  InternVL3-1B  (frozen, optional LoRA) — hidden states from 24 layers
        ▼
   LatentActionAligner  (ActionQuery tokens → aligner attention →
        │                 temporal pooling 56→8 → per-level soft assignment)
        ▼
   z_q_pred (B, 8, 32) ──► frozen Stage-1 ActionDecoder ──► action chunk
                           loss = latent-alignment(z_q_pred, z_gt) + action regression
```

Key dims: `vlm_dim=896`, `code_dim=32`, `num_levels=4`, `num_codes=256`, `action_horizon=8`,
`num_patches=256`, `num_vlm_layers=24`, `num_action_queries=56`, `num_text_queries=8`.

</details>

## 🛠️ Installation

```bash
conda create -n leap_vla python=3.10 -y
conda activate leap_vla
bash install.sh base      # PyTorch 2.5.1 (cu121) + LEAP-VLA (editable)
```

Each benchmark uses its own environment and simulator — see [🧪 Benchmarks](#-benchmarks)
(`bash install.sh libero | libero_plus | calvin`).

> [!NOTE]
> Large artifacts (datasets, checkpoints, VLM weights) are **not** part of the repo — download them
> ([🤗 Checkpoints](#-checkpoints), [📦 Data](#-data)) and pass their paths via CLI flags
> (`--data_root_dir`, `--stage1_checkpoint`, `--bridge_checkpoint`, `--output_dir`). InternVL3-1B is
> pulled from the Hugging Face cache (`OpenGVLab/InternVL3-1B-hf`).

## 🤗 Checkpoints

Pretrained Stage-1 + Stage-2 checkpoints for every benchmark are on Hugging Face:
[**Boyun7/LEAP-VLA**](https://huggingface.co/Boyun7/LEAP-VLA).

| Folder | Evaluated on | Result |
|---|---|:--:|
| `libero_spatial/` | LIBERO-Spatial · LIBERO-plus (spatial) | 98.4% |
| `libero_object/` | LIBERO-Object · LIBERO-plus (object) | 99.4% |
| `libero_goal/` | LIBERO-Goal · LIBERO-plus (goal) | 97.6% |
| `libero_10/` | LIBERO-Long · LIBERO-plus (10) | 93.6% |
| `calvin/` | CALVIN ABC→D | 4.28 avg len |

<details>
<summary><b>Folder contents</b></summary>

```
<benchmark>/                     # libero_spatial · libero_object · libero_goal · libero_10 · calvin
├── bridge/                      # Stage-2 → --bridge_checkpoint
│   ├── bridge.pt                #   Latent Action Aligner
│   ├── vlm_lora/                #   LoRA adapter for OpenGVLab/InternVL3-1B-hf
│   ├── config.json
│   ├── dataset_statistics.json  #   action de-normalization
│   └── optimizer.pt · scheduler.pt · training_state.pt   # only needed to resume training
└── stage1/best.pt               # Stage-1 MSRQ → --stage1_checkpoint
```

</details>

```bash
hf download Boyun7/LEAP-VLA --local-dir checkpoints                              # all (~13 GB)
hf download Boyun7/LEAP-VLA --include "libero_spatial/*" --local-dir checkpoints   # one benchmark (~2.6 GB)
hf download Boyun7/LEAP-VLA --exclude "*/optimizer.pt" --local-dir checkpoints     # inference only (~5 GB)
```

The base VLM `OpenGVLab/InternVL3-1B-hf` is fetched automatically on first use.

## ⚡ Quick start

Predict an action chunk from a camera image (+ wrist image) and an instruction — no simulator needed:

```bash
python scripts/inference.py \
    --bridge_checkpoint checkpoints/libero_spatial/bridge \
    --stage1_checkpoint checkpoints/libero_spatial/stage1/best.pt \
    --image assets/quickstart/libero_spatial_agentview.png \
    --wrist_image assets/quickstart/libero_spatial_wrist.png \
    --instruction "pick up the black bowl between the plate and the ramekin and place it on the plate"
```

> [!TIP]
> No simulator, dataset or benchmark environment is needed — only `bash install.sh base` and one checkpoint
> (`hf download Boyun7/LEAP-VLA --include "libero_spatial/*" --exclude "*/optimizer.pt" --local-dir checkpoints`).

It prints the `(8, 7)` action chunk — per step `[dx, dy, dz, droll, dpitch, dyaw, gripper]`, de-normalized
with the checkpoint's `dataset_statistics.json` (gripper in `[0, 1]`, 1 = open). Optional flags:
`--proprio` (8 values: eef pos, axis-angle, gripper qpos; zeros if omitted), `--unnorm_key`,
`--output actions.json`. From Python:

```python
from leap.policy import LEAPPolicy

policy = LEAPPolicy("checkpoints/libero_spatial/bridge", "checkpoints/libero_spatial/stage1/best.pt")
actions = policy.predict(["agentview.png", "wrist.png"], "put the bowl on the plate", proprio=None)
```

## 📦 Data

- **LIBERO / CALVIN** — RLDS / TFDS format (e.g. `modified_libero_rlds/libero_goal_no_noops`).
  - LIBERO: [openvla/modified_libero_rlds](https://huggingface.co/datasets/openvla/modified_libero_rlds)
    (`libero_{spatial,object,goal,10}_no_noops`)
  - CALVIN ABC→D: [zhouhongyi/calvin_abc_rlds](https://huggingface.co/datasets/zhouhongyi/calvin_abc_rlds)
    (`calvin_abc`, ~50 GB)
- **LeRobot v2** — `data/chunk-*/*.parquet` + `meta/` (info, tasks, episodes).

Both are selected by `--data_format {rlds,lerobot}`. Actions are normalized to `[-1, 1]` with
**BOUNDS_Q99** (`2·(x−q01)/(q99−q01) − 1`, clipped; constant dims → 0) for both formats.

## 🚀 Usage

### Stage 1 — train the MSRQ tokenizer

```bash
# LeRobot dataset
python scripts/train_stage1_msrq.py \
    --data_format lerobot --robot_platform LEROBOT \
    --data_root_dir /abs/path/to/lerobot_dataset \
    --action_dim 7 --action_horizon 8 \
    --num_codes 256 --num_levels 4 --code_dim 32 --hidden_dim 512 --num_layers 4 \
    --batch_size 512 --max_steps 20000 --learning_rate 1e-3 \
    --output_dir /abs/path/to/outputs/stage1_run

# RLDS dataset (e.g. LIBERO): swap the data flags
#   --data_format rlds --robot_platform LIBERO --dataset_name libero_spatial_no_noops \
#   --data_root_dir /abs/path/to/modified_libero_rlds
```

Multi-GPU: `torchrun --standalone --nnodes 1 --nproc-per-node N scripts/train_stage1_msrq.py ...`

### Stage 1 — evaluate (reconstruction + trajectory plots)

```bash
python scripts/test_stage1_models.py \
    --experiment_dir /abs/path/to/outputs/stage1_run \
    --data_format rlds --data_dir /abs/path/to/modified_libero_rlds \
    --dataset_name libero_spatial_no_noops
```

### Stage 2 — train the aligner

```bash
# optional: Flash-Attention 2 for --attn_implementation flash_attention_2 (install after install.sh)
# pip install flash-attn==2.5.5 --no-build-isolation
python scripts/train_libero_bridge_stage2.py \
    --stage1_checkpoint /abs/path/to/outputs/stage1_run/best.pt \
    --data_format rlds --robot_platform LIBERO \
    --data_root_dir /abs/path/to/modified_libero_rlds \
    --dataset_name libero_goal_no_noops \
    --vlm_type internvl3 \
    --batch_size 16 --max_steps 30000 --learning_rate 1e-4 \
    --output_dir /abs/path/to/outputs/bridge_run
```

### Stage 2 — test a checkpoint (offline metrics + plots)

```bash
python scripts/test_bridge_stage2_checkpoint.py \
    --bridge_checkpoint /abs/path/to/outputs/bridge_run/final \
    --stage1_checkpoint  /abs/path/to/outputs/stage1_run/best.pt \
    --data_dir /abs/path/to/modified_libero_rlds \
    --dataset_name libero_goal_no_noops \
    --num_tasks 5 --episodes_per_task 2 \
    --output_dir /abs/path/to/outputs/bridge_test
```

## 🧪 Benchmarks

Each benchmark has its own environment, install command, evaluation command, full results and rollouts:

| Benchmark | Install | What is measured | Guide |
|---|---|---|---|
| **LIBERO** | `bash install.sh libero` | success rate on Spatial / Object / Goal / Long (50 trials per task) | [docs/LIBERO.md](docs/LIBERO.md) |
| **LIBERO-plus** | `bash install.sh libero_plus` | robustness under 7 perturbation dimensions (10,030 tasks) | [docs/LIBERO_PLUS.md](docs/LIBERO_PLUS.md) |
| **CALVIN ABC→D** | `bash install.sh calvin` | average length of 5-task chains in an unseen environment (1000 sequences) | [docs/CALVIN.md](docs/CALVIN.md) |

All reported results use `--center_crop false` (the default).

## 📊 Results

Evaluation logs for the LEAP-VLA results below are in [`results/`](results/):
[LIBERO](results/LIBERO) (per-episode success for each suite),
[CALVIN](results/CALVIN) (per-sequence success rates and the final `result.json`) and
[LIBERO-plus](results/LIBERO-plus) (per-task success for each suite and a per-task breakdown).

### LIBERO (success rate, %)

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
Details, task instructions and logs: [docs/LIBERO.md](docs/LIBERO.md).

<table>
<tr>
<td align="center"><img src="assets/demos/libero_spatial.gif" width="200"><br><b>Spatial</b></td>
<td align="center"><img src="assets/demos/libero_object.gif" width="200"><br><b>Object</b></td>
<td align="center"><img src="assets/demos/libero_goal.gif" width="200"><br><b>Goal</b></td>
<td align="center"><img src="assets/demos/libero_long.gif" width="200"><br><b>Long</b></td>
</tr>
</table>

### CALVIN ABC→D

| Model | Params (B) | Robot PT | 1 | 2 | 3 | 4 | 5 | Avg. len ↑ |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| VLM4VLA | 8.3 | ✗ | 93.5 | 86.4 | 80.7 | 75.8 | 69.3 | 4.06 |
| OpenVLA-OFT | 7 | ✓ | 96.3 | 89.1 | 82.4 | 75.8 | 66.5 | 4.10 |
| UniVLA | 7 | ✓ | 95.5 | 85.8 | 75.4 | 66.9 | 56.5 | 3.80 |
| UP-VLA | 1.3 | △ | 92.8 | 86.5 | 81.5 | 76.9 | 69.9 | 4.08 |
| **LEAP-VLA (Ours)** | **1.0** | ✗ | **96.5** | **92.2** | **86.1** | **79.8** | **73.0** | **4.28** |

Details, sequence instructions and logs: [docs/CALVIN.md](docs/CALVIN.md).

<table>
<tr>
<td align="center"><img src="assets/demos/calvin_1.gif" width="200"><br><b>Sequence 1</b></td>
<td align="center"><img src="assets/demos/calvin_2.gif" width="200"><br><b>Sequence 2</b></td>
<td align="center"><img src="assets/demos/calvin_3.gif" width="200"><br><b>Sequence 3</b></td>
<td align="center"><img src="assets/demos/calvin_4.gif" width="200"><br><b>Sequence 4</b></td>
</tr>
</table>

### LIBERO-plus (success rate, %)

| Model | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **LEAP-VLA (Ours)** | 60.3 | 59.1 | 87.4 | 96.6 | 95.4 | 81.1 | 79.0 | 78.3 |

Total follows the LIBERO-plus official weighted mean over all 10,030 perturbed tasks. Per-task logs and a per-task
breakdown (original task × perturbation) are in [`results/LIBERO-plus`](results/LIBERO-plus); per-suite numbers
and all seven perturbation rollouts: [docs/LIBERO_PLUS.md](docs/LIBERO_PLUS.md).

<table>
<tr>
<td align="center"><img src="assets/demos/libero_plus_camera.gif" width="180"><br><b>Camera</b></td>
<td align="center"><img src="assets/demos/libero_plus_robot.gif" width="180"><br><b>Robot</b></td>
<td align="center"><img src="assets/demos/libero_plus_language.gif" width="180"><br><b>Language</b></td>
<td align="center"><img src="assets/demos/libero_plus_light.gif" width="180"><br><b>Light</b></td>
</tr>
</table>

### Stage 1 — action reconstruction (MSRQ)

MSRQ reconstructs action chunks almost losslessly with full codebook use, while hard-assignment quantizers
(e.g. VQ-VAE) use ~15% of the codebook and distort the trajectory. Same BiCT encoder/decoder, `K = 256`:

| Stage-1 MAE (×10⁻³) ↓ | Spatial | Object | Goal | Long | CALVIN |
|---|:--:|:--:|:--:|:--:|:--:|
| VQ-VAE (EMA) | 77.8 | 73.9 | 116.8 | 53.7 | 48.0 |
| SoftVQ | 4.9 | 6.2 | 13.8 | 4.9 | 2.7 |
| **MSRQ (ours)** | **1.5** | **2.1** | **4.0** | **1.1** | **1.1** |

<table>
<tr>
<td align="center"><img src="assets/stage1/traj_spatial_msrq.png" width="380"><br><b>MSRQ</b> · MAE 0.0015</td>
<td align="center"><img src="assets/stage1/traj_spatial_vqvae.png" width="380"><br><b>VQ-VAE (EMA)</b> · MAE 0.0650</td>
</tr>
</table>

LIBERO-Spatial demonstration (blue = ground truth, red = reconstruction). Paper tables, per-benchmark
comparisons and trajectories for all five benchmarks: [docs/STAGE1.md](docs/STAGE1.md).

### Inference latency (LIBERO-Spatial, single RTX 3090 Ti)

| Method | Params | Inference | Fwd (ms) ↓ | Hz ↑ |
|---|:--:|---|:--:|:--:|
| OpenVLA-7B | 7.5B | autoregressive | 555.6 | 1.8 |
| OpenVLA-OFT | 7.5B | single-pass | 198.2 | 40.4 |
| π₀.₅ | 3.0B | flow matching | 140.2 | 71.3 |
| **LEAP-VLA** | **1B** | **single-pass** | **85.1** | **94.0** |

## 🗂️ Repository layout

<details>
<summary><b>Show tree</b></summary>

```
LEAP-VLA/
├── leap/                        # core library
│   ├── models/quantizers/       # MSRQ (+ VQ-VAE, RVQ, SimVQ, ... for ablations)
│   ├── models/vlms/internvl3.py # InternVL3 VLM wrapper
│   ├── vla/constants.py         # robot platform constants (LIBERO / CALVIN / LeRobot)
│   ├── vla/datasets/rlds/       # shared RLDS / TFDS-OXE pipeline (LIBERO / CALVIN)
│   ├── vla/datasets/lerobot/    # shared LeRobot parquet + BOUNDS_Q99 helpers
│   └── overwatch/               # logging
├── stage1_msrq/                 # Stage-1 package (config · data · models · training)
├── stage2_bridge/               # Stage-2 package (config · data · models · training)
├── leap/policy.py               # standalone LEAPPolicy (load checkpoint, predict actions)
├── experiments/robot/           # LIBERO / LIBERO-plus / CALVIN evaluation (rollouts)
├── scripts/                     # train / test / ablation entry points, inference.py (quick start)
├── configs/                     # YAML configs
├── docs/                        # per-benchmark guides (LIBERO, LIBERO-plus, CALVIN) + Stage-1 results
├── results/                     # evaluation logs behind the reported numbers
├── assets/                      # README figures, rollout GIFs, quick-start images
├── install.sh                   # bash install.sh base | libero | libero_plus | calvin
└── pyproject.toml
```

</details>

## 🙏 Acknowledgements

LEAP-VLA builds on [InternVL3](https://huggingface.co/OpenGVLab/InternVL3-1B-hf) and is evaluated on
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus)
and [CALVIN](https://github.com/mees/calvin). Training data: the RLDS releases
[openvla/modified_libero_rlds](https://huggingface.co/datasets/openvla/modified_libero_rlds) and
[zhouhongyi/calvin_abc_rlds](https://huggingface.co/datasets/zhouhongyi/calvin_abc_rlds). We thank their authors.

## 📝 Citation

If you find LEAP-VLA useful, please consider citing:

```bibtex
@inproceedings{yu2026leapvla,
  title     = {LEAP-VLA: Latent-Enhanced Action Prototyping via Continuous Residual Latent Spaces for Vision-Language-Action Models},
  author    = {Yu, Bo-Yun and Peng, Kuan-Chuan and Hsieh, Jun-Wei},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026},
  url       = {https://eccv.ecva.net/virtual/2026/poster/3297}
}
```

<p align="right"><a href="#-leap-vla">⬆ Back to top</a></p>

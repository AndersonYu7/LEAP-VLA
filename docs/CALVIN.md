# CALVIN ABC→D

Train on environments A, B, C and evaluate on the unseen environment D: 1000 fixed sequences of
5 chained subtasks; the score is the average number of consecutive subtasks completed (0–5).

## 1. Environment

```bash
conda create -n leap_calvin python=3.10 -y && conda activate leap_calvin

# from the LEAP-VLA repo root
git clone --recurse-submodules https://github.com/mees/calvin.git
git -C calvin checkout fa03f01 && git -C calvin submodule update --init --recursive
bash install.sh calvin          # PyTorch + LEAP-VLA + CALVIN (pinned deps)
export CALVIN_ROOT=$(pwd)/calvin
```

`install.sh calvin` installs the build tools for the legacy CALVIN packages, the pinned dependencies in
`experiments/robot/calvin/calvin_requirements.txt`, and `tacto`, `calvin_env` and `calvin_models` in
editable mode **without** their own (outdated) dependency pins.

The evaluation reads only one file from the CALVIN dataset:
`$CALVIN_ROOT/dataset/task_ABC_D/validation/.hydra/merged_config.yaml`
(from the `task_ABC_D` split; the full dataset is not needed for evaluation).

## 2. Data (for training)

[zhouhongyi/calvin_abc_rlds](https://huggingface.co/datasets/zhouhongyi/calvin_abc_rlds) — `calvin_abc`
in RLDS format (~50 GB). Pass the folder with `--data_root_dir` (see the main README for training).

## 3. Evaluation

Pretrained checkpoints: [README → 🤗 Checkpoints](../README.md#-checkpoints).

```bash
CUDA_VISIBLE_DEVICES=0 \
python experiments/robot/calvin/run_calvin_eval_bridge_stage2.py \
    --bridge_checkpoint checkpoints/calvin/bridge \
    --stage1_checkpoint checkpoints/calvin/stage1/best.pt \
    --num_sequences 1000 --center_crop false
```

- Outputs go to `./evaluation_results/calvin/<time>_<save_version>_<checkpoint>/`:
  `success_rate.txt` (running chain success after every sequence), `result.json` (final average length,
  chain success rates and per-subtask counts) and rollout videos.
- A full run takes roughly 10–14 h on one RTX 3090 Ti (~40–50 s per sequence).
- Each subtask runs for at most 80 iterations × 10 steps (temporal ensembling over 3 overlapping
  predictions), following the reference evaluation used for the reported result — not the 360-step
  `EP_LEN` of the official CALVIN script.

## 4. Results

| Model | Params (B) | Robot PT | 1 | 2 | 3 | 4 | 5 | Avg. len ↑ |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| VLM4VLA | 8.3 | ✗ | 93.5 | 86.4 | 80.7 | 75.8 | 69.3 | 4.06 |
| OpenVLA-OFT | 7 | ✓ | 96.3 | 89.1 | 82.4 | 75.8 | 66.5 | 4.10 |
| UniVLA | 7 | ✓ | 95.5 | 85.8 | 75.4 | 66.9 | 56.5 | 3.80 |
| UP-VLA | 1.3 | △ | 92.8 | 86.5 | 81.5 | 76.9 | 69.9 | 4.08 |
| **LEAP-VLA (Ours)** | **1.0** | ✗ | **96.5** | **92.2** | **86.1** | **79.8** | **73.0** | **4.28** |

Per-sequence success rates and the final `result.json` (avg. len 4.276): [`results/CALVIN`](../results/CALVIN).

<table>
<tr>
<td align="center"><img src="../assets/demos/calvin_1.gif" width="200"><br><b>Sequence 1</b></td>
<td align="center"><img src="../assets/demos/calvin_2.gif" width="200"><br><b>Sequence 2</b></td>
<td align="center"><img src="../assets/demos/calvin_3.gif" width="200"><br><b>Sequence 3</b></td>
<td align="center"><img src="../assets/demos/calvin_4.gif" width="200"><br><b>Sequence 4</b></td>
</tr>
</table>

Four 5/5 sequences (static camera) from the evaluated checkpoint:

- **Sequence 1**: turn off LED → push into drawer → lift blue block (drawer) → place in slider → close drawer
- **Sequence 2**: open drawer → lift pink block (table) → place in slider → turn on lightbulb → rotate blue block left
- **Sequence 3**: lift red block (slider) → stack block → move slider left → turn off LED → open drawer
- **Sequence 4**: turn on lightbulb → push red block right → move slider left → lift red block (table) → stack block

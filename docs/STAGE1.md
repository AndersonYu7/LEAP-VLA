# Stage 1 — Action reconstruction with MSRQ

Stage 1 learns the action latent space from action chunks alone (no vision or language). Here we compare
**MSRQ** against 11 quantizers under the same BiCT encoder/decoder, `K = 256` prototypes and 10K training
steps, on all five benchmarks. Reconstruction is evaluated on consecutive trajectories: every action chunk
of an episode is encoded, quantized and decoded, and compared with the ground truth.

- **Ent.** — entropy ratio `H(·) / log K × 100%` (how evenly prototypes are used)
- **Eff.** — effective count `exp(H(·))` (equivalent number of uniformly used prototypes, max 256)
- **MAE** — reconstruction error on normalized actions (×10⁻³ in the tables)

## Paper tables

<p align="center"><img src="../assets/stage1/paper_table_spatial_calvin.png" width="90%" alt="Table 2: LIBERO-Spatial and CALVIN"></p>
<p align="center"><img src="../assets/stage1/paper_table_object_goal_long.png" width="90%" alt="Table S2: LIBERO-Object, Goal and Long"></p>

## Method comparison per benchmark

Same runs as the tables above, plotted per benchmark (MSRQ in green).

<details open>
<summary><b>LIBERO-Spatial</b></summary>
<p align="center"><img src="../assets/stage1/summary_spatial.png" width="95%"></p>
</details>
<details>
<summary><b>LIBERO-Object</b></summary>
<p align="center"><img src="../assets/stage1/summary_object.png" width="95%"></p>
</details>
<details>
<summary><b>LIBERO-Goal</b></summary>
<p align="center"><img src="../assets/stage1/summary_goal.png" width="95%"></p>
</details>
<details>
<summary><b>LIBERO-Long</b></summary>
<p align="center"><img src="../assets/stage1/summary_long.png" width="95%"></p>
</details>
<details>
<summary><b>CALVIN ABC→D</b></summary>
<p align="center"><img src="../assets/stage1/summary_calvin.png" width="95%"></p>
</details>

## Trajectory reconstruction: MSRQ vs. VQ-VAE

One full demonstration per benchmark. Each panel is one action dimension (x, y, z, roll, pitch, yaw,
gripper); **blue** = ground truth, **red dashed** = Stage-1 reconstruction, shaded = error. MSRQ follows the
trajectory almost exactly, including small rotations; the hard-assignment VQ-VAE (EMA) quantizes the motion
into steps and drifts on the rotation dimensions.

| Benchmark | Episode (task 0) | Steps | MSRQ MAE | VQ-VAE (EMA) MAE |
|---|---|:--:|:--:|:--:|
| LIBERO-Spatial | pick up the black bowl next to the cookie box and place it on the plate | 110 | **0.0015** | 0.0650 |
| LIBERO-Object | pick up the orange juice and place it in the basket | 143 | **0.0020** | 0.0735 |
| LIBERO-Goal | put the bowl on the plate | 112 | **0.0047** | 0.1118 |
| LIBERO-Long | put the white mug on the left plate and put the yellow and white mug on the right plate | 214 | **0.0010** | 0.0479 |
| CALVIN ABC→D | pull the drawer | 65 | **0.0009** | 0.0430 |

<table>
<tr><th>Benchmark</th><th>MSRQ (ours)</th><th>VQ-VAE (EMA)</th></tr>
<tr><td><b>LIBERO-Spatial</b></td>
<td><img src="../assets/stage1/traj_spatial_msrq.png" width="400"></td>
<td><img src="../assets/stage1/traj_spatial_vqvae.png" width="400"></td></tr>
<tr><td><b>LIBERO-Object</b></td>
<td><img src="../assets/stage1/traj_object_msrq.png" width="400"></td>
<td><img src="../assets/stage1/traj_object_vqvae.png" width="400"></td></tr>
<tr><td><b>LIBERO-Goal</b></td>
<td><img src="../assets/stage1/traj_goal_msrq.png" width="400"></td>
<td><img src="../assets/stage1/traj_goal_vqvae.png" width="400"></td></tr>
<tr><td><b>LIBERO-Long</b></td>
<td><img src="../assets/stage1/traj_long_msrq.png" width="400"></td>
<td><img src="../assets/stage1/traj_long_vqvae.png" width="400"></td></tr>
<tr><td><b>CALVIN ABC→D</b></td>
<td><img src="../assets/stage1/traj_calvin_msrq.png" width="400"></td>
<td><img src="../assets/stage1/traj_calvin_vqvae.png" width="400"></td></tr>
</table>

## Reproduce

```bash
python scripts/train_stage1_msrq.py ...        # see the main README (Stage 1 — train)
python scripts/test_stage1_models.py \
    --experiment_dir /abs/path/to/outputs/stage1_run   # run dir (or ablation dir) with best.pt \
    --data_format rlds --data_dir /abs/path/to/modified_libero_rlds \
    --dataset_name libero_spatial_no_noops
```

The quantizer comparison is produced by `scripts/ablation1_quantization.py` (training) and
`scripts/test_ablation1_models.py` (trajectory evaluation and plots).

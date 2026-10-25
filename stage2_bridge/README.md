# Latent Action Aligner for MSRQ Latent Prediction (Stage 2)

Implementation of a bridge architecture that predicts MSRQ latent codes from VLM features using the ActionQuery mechanism.

## 📋 Overview

### Architecture

```
VLM (InternVL3, frozen) → 24層 Transformer hidden states
                                    ↓
                    [Extract C^R and C^AQ features]
                                    ↓
                    C^R: 所有層的 visual patches (B, 24, 256, 896)
                    C^AQ: 所有層的 ActionQuery tokens (B, 24, 56, 896)
                                    ↓
                    [Layer-wise Aggregation - 可學習權重]
                                    ↓
                    C^R_pooled: (B, 256, 896)
                    C^AQ_pooled: (B, 56, 896)
                                    ↓
                    [Bridge Attention - 3個組件]
                                    ↓
                    1. Cross-Attn(C^R) * tanh(g)  ← explicit gating
                    2. Cross-Attn(C^AQ)            ← no gating
                    3. Proprio Embedding           ← from proprio_projector
                                    ↓
                    [Concat 三個特徵 → FFN]
                                    ↓
                    Bridged Features: (B, 56, 896)
                                    ↓
                    [Temporal Pooling - Attention]
                                    ↓
                    56 tokens → 8 timesteps (B, 8, 896)
                                    ↓
                    [Per-Level Soft Assignment - 4 levels]
                                    ↓
                    z_q_pred = Σ_l z_q^(l)  (B, 8, 32)
```

### Training Flow

```python
# Forward Pass
1. VLM(images, text, proprio) → multi_layer_hidden_states (frozen)
2. Stage1_Encoder(actions_gt) → z_gt (frozen)
3. Bridge(multi_layer_hidden_states, proprio) → z_q_pred (trainable)
4. Stage1_Decoder(z_q_pred) → actions_pred (frozen)

# Loss Computation
loss_z_q = MSE(z_q_pred, z_gt)  # 主要損失
loss_action = MAE(actions_pred, actions_gt)  # 輔助損失
total_loss = loss_z_q + λ * loss_action
```

## 🗂️ File Structure

```
vla_stage2_bridge/
├── __init__.py                   # Package initialization
├── config.py                     # Stage2BridgeConfig
├── README.md                     # This file
├── models/
│   ├── __init__.py
│   ├── latent_action_aligner.py    # LatentActionAligner
│   └── stage1_interface.py      # Stage1MSRQModels (encoder/decoder)
├── data/
│   ├── __init__.py
│   └── dataset.py                # Dataloader creation
├── training/
│   ├── __init__.py
│   ├── trainer.py                # Stage2BridgeTrainer
│   └── losses.py                 # Loss functions
└── utils/
    ├── __init__.py
    └── helpers.py                # Utility functions

scripts/
├── train_bridge_stage2.py       # Main training script
└── test_bridge_stage2.py        # Test script

configs/
└── bridge_stage2_default.yaml   # Default configuration
```

## 🚀 Quick Start

### 1. Test Architecture

First, test the bridge architecture with dummy data:

```bash
python scripts/test_bridge_stage2.py
```

This will verify:
- Stage 1 models load correctly
- Bridge forward pass works
- Loss computation is correct
- Gradients flow properly

### 2. Single GPU Training

```bash
python scripts/train_bridge_stage2.py
```

### 3. Multi-GPU Training

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 4 \
    scripts/train_bridge_stage2.py
```

### 4. Custom Configuration

```bash
python scripts/train_bridge_stage2.py --config configs/bridge_custom.yaml
```

### 5. Override Config Values

```bash
python scripts/train_bridge_stage2.py \
    --stage1_checkpoint /path/to/msrq.pt \
    --dataset_name libero_spatial_no_noops \
    --batch_size 32 \
    --learning_rate 2e-4 \
    --max_steps 50000 \
    --use_wandb
```

## ⚙️ Configuration

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `stage1_checkpoint` | `outputs/.../best.pt` | Path to Stage 1 MSRQ checkpoint |
| `data_root_dir` | `/path/to/datasets` | Root directory for RLDS datasets |
| `dataset_name` | `libero_spatial_no_noops` | Dataset name |
| `vlm_model_name` | `OpenGVLab/InternVL3-1B-hf` | VLM model |
| `batch_size` | 16 | Batch size per GPU |
| `learning_rate` | 1e-4 | Learning rate |
| `lambda_action` | 0.1 | Weight for action reconstruction loss |
| `max_steps` | 20000 | Maximum training steps |
| `stage2_data_mode` | `direct` | Data loading mode (cache/direct/rlds) |

### Data Loading Modes

1. **`cache`** (Fastest): Load from pre-built cache
   - Requires running `scripts/build_stage2_cache.py` first
   - Fastest training, highest RAM usage

2. **`direct`** (Recommended): Process RLDS to RAM at startup
   - No cache file needed
   - Slower startup, fast training

3. **`rlds`** (Slowest): Stream from RLDS
   - Lowest memory usage
   - Slowest training

## 📊 Model Details

### Frozen Components
- VLM (InternVL3-1B): 896 hidden dim, 24 transformer layers
- Stage 1 ActionEncoder: actions → z_e
- Stage 1 MSRQ Quantizer: z_e → z_q (4-level, 256 prototypes per level)
- Stage 1 ActionDecoder: z_q → actions

### Trainable Components (Bridge)
- Layer-wise aggregation weights (24 layers)
- Cross-attention modules (C^R, C^AQ)
- Proprio projector
- Bridge FFN (concat → projection)
- Temporal pooling (56 → 8 timesteps)
- Per-level assignment heads (4 levels)

### Parameters
- **Total Bridge Parameters**: ~5-10M
- **Trainable**: ~5-10M
- **Frozen**: VLM (~900M) + Stage 1 (~2M)

## 📈 Expected Training Time

| Setup | Time per Step | Total Time (20k steps) |
|-------|---------------|------------------------|
| 1x A100 (40GB) | ~0.5s | ~3 hours |
| 4x A100 (40GB) | ~0.2s | ~1 hour |
| 1x RTX 3090 (24GB) | ~1.0s | ~6 hours |

## 🔍 Monitoring

### W&B Metrics

Training metrics logged:
- `loss/total`: Total loss
- `loss/z_q`: MSE on latent codes
- `loss/action`: MAE on reconstructed actions
- `metrics/z_q_mae`: MAE on latent codes
- `metrics/action_mae`: MAE on reconstructed actions
- `lr`: Learning rate
- `aux/gate_value`: Gating value for C^R
- `layer_weights/layer_X`: Layer aggregation weights

### Console Output

```
[Step    100] Loss: 0.1234 (z_q: 0.0800, action: 0.0434) | MAE: z_q=0.0750, action=0.0150 | LR: 1.00e-04 | Time: 0.523s
```

## 💾 Checkpoints

Checkpoints saved every 2000 steps to `outputs/Bridge-Stage2--{dataset}--{timestamp}/`:

```
checkpoint-2000/
├── bridge.pt              # Bridge model state dict
├── optimizer.pt           # Optimizer state
├── scheduler.pt           # Scheduler state
└── training_state.pt      # Step, epoch, best loss
```

## 🐛 Troubleshooting

### Issue: Out of Memory

**Solutions:**
1. Reduce `batch_size` (default: 16 → 8)
2. Use gradient checkpointing (not implemented yet)
3. Use mixed precision (already using bfloat16)

### Issue: Stage 1 Checkpoint Not Found

**Check:**
```python
import torch
checkpoint = torch.load("/path/to/checkpoint.pt")
print(checkpoint.keys())
```

**Expected keys:**
- `quantizer.prototypes.0` through `quantizer.prototypes.3`
- `encoder.*`
- `decoder.*`

### Issue: Slow Data Loading

**Solutions:**
1. Use `stage2_data_mode: "cache"` after building cache
2. Increase `num_workers` (default: 4)
3. Use SSD instead of HDD for datasets

### Issue: Training Unstable

**Solutions:**
1. Reduce `learning_rate` (1e-4 → 5e-5)
2. Increase `warmup_ratio` (0.05 → 0.1)
3. Reduce `lambda_action` (0.1 → 0.05)

## 📝 Citation

If you use this code, please cite:

```bibtex
@inproceedings{yu2026leapvla,
  title     = {LEAP-VLA: Latent-Enhanced Action Prototyping via Continuous Residual Latent Spaces for Vision-Language-Action Models},
  author    = {Yu, Bo-Yun and Peng, Kuan-Chuan and Hsieh, Jun-Wei},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026},
  url       = {https://eccv.ecva.net/virtual/2026/poster/3297}
}
```

## 📧 Contact

For questions or issues, please open an issue on GitHub.

"""
Configuration for Latent Action Aligner Stage 2 Training
"""

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Optional
import yaml


@dataclass
class Stage2BridgeConfig:
    """Configuration for Latent Action Aligner Stage 2 training."""

    # ===== Paths =====
    stage1_checkpoint: str = field(
        default="outputs/stage1_msrq/best.pt",
        metadata={"help": "Path to Stage 1 MSRQ checkpoint"}
    )
    data_root_dir: str = field(
        default="datasets/modified_libero_rlds",
        metadata={"help": "Root directory containing RLDS datasets"}
    )
    dataset_name: str = field(
        default="libero_spatial_no_noops",
        metadata={"help": "Dataset name"}
    )
    output_dir: str = field(
        default="outputs/Bridge-Stage2",
        metadata={"help": "Output directory for checkpoints and logs"}
    )

    # ===== Robot Platform =====
    robot_platform: str = field(
        default="LIBERO",
        metadata={"help": "Robot platform: LIBERO, ALOHA, BRIDGE, CALVIN"}
    )

    # ===== Model Architecture =====
    vlm_type: str = field(
        default="internvl3",
        metadata={"help": "VLM backbone type: 'internvl3' or 'smolvlm'"}
    )
    vlm_model_name: str = field(
        default="OpenGVLab/InternVL3-1B-hf",
        metadata={"help": "VLM model name or path"}
    )
    attn_implementation: Optional[str] = field(
        default=None,
        metadata={"help": "Attention implementation: 'flash_attention_2', 'sdpa', or None for default"}
    )
    vlm_dim: int = field(
        default=896,
        metadata={"help": "VLM hidden dimension"}
    )
    code_dim: int = field(
        default=32,
        metadata={"help": "MSRQ latent code dimension"}
    )
    num_prototypes: int = field(
        default=256,
        metadata={"help": "Number of prototypes per level"}
    )
    num_levels: int = field(
        default=4,
        metadata={"help": "Number of MSRQ levels"}
    )
    action_horizon: int = field(
        default=8,
        metadata={"help": "Action horizon (number of timesteps)"}
    )
    action_dim: int = field(
        default=7,
        metadata={"help": "Action dimension"}
    )
    num_action_queries: int = field(
        default=56,
        metadata={"help": "[Deprecated] No longer used. Kept for backward compatibility with saved configs."}
    )
    num_patches: int = field(
        default=256,
        metadata={"help": "Number of visual patches from VLM"}
    )
    num_vlm_layers: int = field(
        default=24,
        metadata={"help": "Number of VLM transformer layers (excluding embedding)"}
    )
    proprio_dim: int = field(
        default=8,
        metadata={"help": "Proprioception dimension"}
    )
    use_proprio: bool = field(
        default=True,
        metadata={"help": "Whether to use proprioception"}
    )

    # ===== Bridge Architecture =====
    num_heads: int = field(
        default=8,
        metadata={"help": "Number of attention heads in Bridge"}
    )
    num_text_queries: int = field(
        default=8,
        metadata={"help": "Number of learnable queries in TextPooler (attention pooling for text tokens)"}
    )
    dropout: float = field(
        default=0.1,
        metadata={"help": "Dropout rate"}
    )

    # ===== LoRA (for VLM fine-tuning) =====
    lora_rank: int = field(
        default=32,
        metadata={"help": "Rank of LoRA weight matrix"}
    )
    lora_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout applied to LoRA weights"}
    )
    lora_target_modules: str = field(
        default="all-linear",
        metadata={"help": "Target modules for LoRA (e.g., 'all-linear', 'qkv', etc.)"}
    )
    merge_lora_at_end: bool = field(
        default=False,
        metadata={"help": "Merge LoRA weights into base model at the end of training"}
    )

    # ===== Temperature (Fixed) =====
    temperature: float = field(
        default=0.177,  # 1/sqrt(32)
        metadata={"help": "Fixed temperature for soft assignment"}
    )

    # ===== Mixed Precision =====
    use_amp: bool = field(
        default=True,
        metadata={"help": "Use bf16 autocast for Bridge forward/backward (no GradScaler needed)"}
    )

    # ===== Training =====
    batch_size: int = field(
        default=16,
        metadata={"help": "Batch size per GPU"}
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "Gradient accumulation steps. Effective batch = batch_size * accumulation_steps * num_gpus"}
    )
    learning_rate: float = field(
        default=1e-4,
        metadata={"help": "Learning rate"}
    )
    weight_decay: float = field(
        default=0.01,
        metadata={"help": "Weight decay"}
    )
    warmup_ratio: float = field(
        default=0.05,
        metadata={"help": "Warmup ratio"}
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Gradient clipping norm"}
    )
    lambda_action: float = field(
        default=1.0,
        metadata={"help": "Weight for action reconstruction loss (gradients now flow through decoder)"}
    )
    lambda_cosine: float = field(
        default=0.5,
        metadata={"help": "Weight for cosine similarity loss on z_q"}
    )
    max_steps: int = field(
        default=20000,
        metadata={"help": "Maximum training steps"}
    )

    # ===== Data Loading =====
    # data_format: "rlds" (original) or "lerobot" (LeRobot parquet+video)
    data_format: str = field(
        default="rlds",
        metadata={"help": "Data format: rlds or lerobot"}
    )
    camera_views: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Camera view keys for LeRobot (auto-detected if None)"}
    )
    # Multi-subset LeRobot mode: load N subset directories with N per-subset
    # instructions and concatenate. When set, overrides data_root_dir for the
    # LeRobot loader. Used to enable per-category language conditioning when
    # the original task descriptions are uniform across subsets.
    data_roots: Optional[List[str]] = field(
        default=None,
        metadata={"help": "List of LeRobot subset directories (multi-subset mode)"}
    )
    instructions: Optional[List[str]] = field(
        default=None,
        metadata={"help": "Per-subset instruction strings (must match data_roots length)"}
    )
    # Supports three modes:
    # - "cache": Load from pre-built cache (fastest, requires build_stage2_cache.py)
    # - "direct": Process RLDS to RAM at startup (no cache file, slower startup)
    # - "rlds": Stream from RLDS (slowest, lowest memory)
    stage2_data_mode: str = field(
        default="direct",
        metadata={"help": "Data loading mode: cache, direct, or rlds"}
    )
    stage2_cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to Stage 2 cache (for 'cache' mode)"}
    )
    num_images_in_input: int = field(
        default=2,
        metadata={"help": "Number of input images (primary + wrist)"}
    )
    image_aug: bool = field(
        default=False,
        metadata={"help": "Use image augmentation"}
    )
    shuffle_buffer_size: int = field(
        default=100000,
        metadata={"help": "Shuffle buffer size for RLDS"}
    )

    # ===== Logging =====
    log_freq: int = field(
        default=100,
        metadata={"help": "Logging frequency (steps)"}
    )
    save_freq: int = field(
        default=2000,
        metadata={"help": "Checkpoint save frequency (steps)"}
    )
    eval_freq: int = field(
        default=1000,
        metadata={"help": "Evaluation frequency (steps)"}
    )
    use_wandb: bool = field(
        default=False,
        metadata={"help": "Use Weights & Biases"}
    )
    wandb_entity: str = field(
        default="your-entity",
        metadata={"help": "W&B entity"}
    )
    wandb_project: str = field(
        default="vla-bridge",
        metadata={"help": "W&B project name"}
    )
    run_id_note: Optional[str] = field(
        default=None,
        metadata={"help": "Optional note to add to run ID"}
    )

    # ===== Misc =====
    seed: int = field(
        default=42,
        metadata={"help": "Random seed"}
    )
    num_workers: int = field(
        default=4,
        metadata={"help": "Number of data loading workers"}
    )

    def save_yaml(self, path: str):
        """Save config to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)

    @classmethod
    def load_yaml(cls, path: str):
        """Load config from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        # Ignore keys of removed options (e.g. use_attn_head) still present in older saved configs
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in config_dict.items() if k in known})

    # VLM default hyperparameters
    VLM_DEFAULTS = {
        "internvl3": {"vlm_dim": 896, "num_vlm_layers": 24, "num_patches_per_image": 256},
        "smolvlm":   {"vlm_dim": 960, "num_vlm_layers": 32, "num_patches_per_image": 64},
    }

    def auto_configure_vlm(self):
        """Set vlm_dim, num_vlm_layers, and num_patches based on vlm_type."""
        if self.vlm_type not in self.VLM_DEFAULTS:
            raise ValueError(f"Unknown vlm_type: {self.vlm_type}. Must be one of {list(self.VLM_DEFAULTS.keys())}")
        defaults = self.VLM_DEFAULTS[self.vlm_type]
        self.vlm_dim = defaults["vlm_dim"]
        self.num_vlm_layers = defaults["num_vlm_layers"]
        self.num_patches = defaults["num_patches_per_image"] * self.num_images_in_input

    def validate(self):
        """Validate configuration."""
        assert self.vlm_type in self.VLM_DEFAULTS, \
            f"Unknown vlm_type: {self.vlm_type}. Must be one of {list(self.VLM_DEFAULTS.keys())}"
        assert Path(self.stage1_checkpoint).exists(), \
            f"Stage 1 checkpoint not found: {self.stage1_checkpoint}"
        assert Path(self.data_root_dir).exists(), \
            f"Data root directory not found: {self.data_root_dir}"
        assert self.stage2_data_mode in ["cache", "direct", "rlds"], \
            f"Invalid data mode: {self.stage2_data_mode}"
        if self.stage2_data_mode == "cache":
            assert self.stage2_cache_dir is not None, \
                "stage2_cache_dir must be specified for 'cache' mode"

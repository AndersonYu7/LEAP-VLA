"""
Configuration for Stage 1 MSRQ Training
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class Stage1MSRQConfig:
    """Configuration for Stage 1 MSRQ action tokenizer training."""

    # ===== Paths =====
    data_root_dir: str = field(
        default="datasets/modified_libero_rlds",
        metadata={"help": "Root directory containing RLDS datasets"}
    )
    dataset_name: str = field(
        default="libero_spatial_no_noops",
        metadata={"help": "Dataset name"}
    )
    output_dir: str = field(
        default="outputs/Stage1-MSRQ",
        metadata={"help": "Output directory for checkpoints and logs"}
    )

    # ===== Data Format =====
    data_format: str = field(
        default="rlds",
        metadata={"help": "Data format: rlds or lerobot"}
    )

    # ===== Robot Platform =====
    robot_platform: str = field(
        default="LIBERO",
        metadata={"help": "Robot platform: LIBERO, ALOHA, BRIDGE, CALVIN, LEROBOT"}
    )

    # ===== Architecture =====
    action_dim: int = field(
        default=7,
        metadata={"help": "Action dimension"}
    )
    action_horizon: int = field(
        default=8,
        metadata={"help": "Number of action timesteps per sample"}
    )
    code_dim: int = field(
        default=32,
        metadata={"help": "Latent code dimension"}
    )
    hidden_dim: int = field(
        default=512,
        metadata={"help": "Encoder/Decoder hidden dimension"}
    )
    num_layers: int = field(
        default=4,
        metadata={"help": "Number of Transformer layers in encoder/decoder"}
    )
    num_heads: int = field(
        default=8,
        metadata={"help": "Number of attention heads"}
    )

    # ===== MSRQ =====
    num_codes: int = field(
        default=256,
        metadata={"help": "Number of codebook entries per level"}
    )
    num_levels: int = field(
        default=4,
        metadata={"help": "Number of residual quantization levels"}
    )
    temperature: float = field(
        default=0.1,
        metadata={"help": "Initial temperature for soft assignment"}
    )
    learnable_temperature: bool = field(
        default=True,
        metadata={"help": "Whether temperature is learnable"}
    )
    learnable_scales: bool = field(
        default=True,
        metadata={"help": "Whether level scales are learnable"}
    )
    temperature_min: Optional[float] = field(
        default=None,
        metadata={"help": "Temperature lower bound (None=unclamped), e.g. 0.07"}
    )
    temperature_max: Optional[float] = field(
        default=None,
        metadata={"help": "Temperature upper bound (None=unclamped), e.g. 0.5"}
    )
    entropy_reg_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for entropy regularization loss"}
    )

    # ===== Training =====
    batch_size: int = field(
        default=512,
        metadata={"help": "Batch size"}
    )
    learning_rate: float = field(
        default=1e-3,
        metadata={"help": "Learning rate"}
    )
    weight_decay: float = field(
        default=0.01,
        metadata={"help": "Weight decay"}
    )
    max_steps: int = field(
        default=10000,
        metadata={"help": "Maximum training steps"}
    )
    warmup_steps: int = field(
        default=1000,
        metadata={"help": "Warmup steps for OneCycleLR scheduler"}
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Gradient clipping norm"}
    )

    # ===== Logging =====
    log_freq: int = field(
        default=50,
        metadata={"help": "Logging frequency (steps)"}
    )
    save_freq: int = field(
        default=2500,
        metadata={"help": "Checkpoint save frequency (steps)"}
    )
    eval_freq: int = field(
        default=2500,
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
        default="vla-stage1-msrq",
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
    max_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum samples to cache from RLDS (None = all)"}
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
        return cls(**config_dict)

    def validate(self):
        """Validate configuration."""
        assert Path(self.data_root_dir).exists(), \
            f"Data root directory not found: {self.data_root_dir}"
        assert self.robot_platform in ["LIBERO", "ALOHA", "BRIDGE", "CALVIN", "LEROBOT"], \
            f"Invalid robot_platform: {self.robot_platform}"
        assert self.action_dim > 0, "action_dim must be positive"
        assert self.action_horizon > 0, "action_horizon must be positive"
        assert self.num_codes > 0, "num_codes must be positive"
        assert self.num_levels > 0, "num_levels must be positive"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"
        assert self.max_steps > 0, "max_steps must be positive"

"""
Quantizer Module for Ablation 1 Experiment
============================================

This module contains implementations of various vector quantization methods
for comparing quantization approaches in the LEAP-VLA paper.

GitHub References:
- VQ-VAE: https://github.com/ritheshkumar95/pytorch-vqvae (NeurIPS'17)
- RVQ/SoundStream: https://github.com/lucidrains/vector-quantize-pytorch (TASLP'21)
- SimVQ: https://github.com/youngsheen/SimVQ (ICCV'25)
- OptVQ: https://github.com/Neur-IO/OptVQ (CVPR'24)
- SoftVQ-VAE: https://github.com/Hhhhhhao/continuous_tokenizer (CVPR'25)
"""

from .base import BaseQuantizer
from .vq_vae import VQVAEGradient, VQVAEEMA
from .rvq import RVQEMA, RVQCommitment
from .sim_vq import SimVQ, SimRVQ, SimVQOptVQ
from .opt_vq import OptVQ, OptRVQ
from .soft_vq import SoftVQ, SoftRVQ
from .msrq import MSRQ
from .hybrid import HybridQuantizer

__all__ = [
    'BaseQuantizer',
    # Discrete - Single Level
    'VQVAEGradient',
    'VQVAEEMA',
    'SimVQ',
    'OptVQ',
    'SimVQOptVQ',
    # Discrete - Multi Level (RVQ)
    'RVQEMA',
    'RVQCommitment',
    'SimRVQ',
    'OptRVQ',
    # Continuous
    'SoftVQ',
    'SoftRVQ',
    'MSRQ',
    # Hybrid
    'HybridQuantizer',
]

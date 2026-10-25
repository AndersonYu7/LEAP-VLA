"""LEAP-VLA slim core: action quantizers (MSRQ/VQ-VAE), the InternVL3 VLM,
robot constants, and the RLDS + LeRobot data pipelines.

Kept intentionally import-light: submodules are imported explicitly by callers
(e.g. ``from leap.models.quantizers.msrq import MSRQ``) so that importing
``leap`` never drags in the full model stack.
"""

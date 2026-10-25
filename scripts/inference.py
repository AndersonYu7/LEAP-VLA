"""
inference.py

Quick start: predict an action chunk from an image (+ wrist image) and an instruction.

Usage:
    python scripts/inference.py \
        --bridge_checkpoint /abs/path/to/bridge_run/final \
        --stage1_checkpoint /abs/path/to/stage1_run/best.pt \
        --image assets/quickstart/libero_spatial_agentview.png \
        --wrist_image assets/quickstart/libero_spatial_wrist.png \
        --instruction "pick up the black bowl between the plate and the ramekin and place it on the plate"

Prints the (8, 7) action chunk; add --output actions.json to save it.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from leap.policy import LEAPPolicy  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="LEAP-VLA single-observation inference")
    parser.add_argument("--bridge_checkpoint", required=True, help="Stage-2 checkpoint dir (bridge.pt, config.json, vlm_lora/)")
    parser.add_argument("--stage1_checkpoint", required=True, help="Stage-1 MSRQ checkpoint (best.pt)")
    parser.add_argument("--image", required=True, help="Third-person camera image")
    parser.add_argument("--wrist_image", default=None, help="Wrist camera image (recommended; models use both views)")
    parser.add_argument("--instruction", required=True, help="Task instruction")
    parser.add_argument("--proprio", type=float, nargs="+", default=None,
                        help="Robot state (LIBERO: eef pos 3 + axis-angle 3 + gripper qpos 2); zeros if omitted")
    parser.add_argument("--unnorm_key", default=None, help="Key in dataset_statistics.json (default: the only/first key)")
    parser.add_argument("--device", default=None, help="cuda / cuda:1 / cpu (default: cuda if available)")
    parser.add_argument("--output", default=None, help="Optional JSON file for the predicted actions")
    args = parser.parse_args()

    if args.wrist_image is None:
        logger.warning("No --wrist_image given; reusing --image for the wrist view (predictions may degrade)")
    if args.proprio is None:
        logger.warning("No --proprio given; using zeros")

    policy = LEAPPolicy(args.bridge_checkpoint, args.stage1_checkpoint, unnorm_key=args.unnorm_key, device=args.device)
    images = [args.image, args.wrist_image or args.image]
    actions = policy.predict(images, args.instruction, args.proprio)

    np.set_printoptions(precision=4, suppress=True)
    print(f"\nInstruction: {args.instruction}")
    print(f"Action chunk {actions.shape}  [dx, dy, dz, droll, dpitch, dyaw, gripper(1=open)]:")
    print(actions)

    if args.output:
        with open(args.output, "w") as f:
            json.dump({"instruction": args.instruction, "unnorm_key": policy.unnorm_key,
                       "actions": actions.tolist()}, f, indent=2)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()

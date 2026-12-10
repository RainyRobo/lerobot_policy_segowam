# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare one deterministic RGB-D action chunk with the original implementation.

This checks model agreement, not task success rate. The reference checkout must
be installed with its dependencies in the same environment (including OmegaConf).
Only one full model occupies the GPU at a time.
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors

from lerobot_policy_segowam.configuration_segowam import CAMERAS, SeGoWAMConfig
from lerobot_policy_segowam.modeling_segowam import SeGoWAMPolicy


def main() -> None:
    """Load source and native models sequentially and compare physical joint actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-repo", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument(
        "--roundtrip-output", type=Path, help="Also save/reload the full policy in a new directory"
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.reference_repo.resolve() / "src"))
    from wam.policies.robotwin import RobotwinPolicy

    rng = np.random.default_rng(42)
    observation: dict[str, Any] = {
        "images": {camera: rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for camera in CAMERAS},
        "depths_mm": {camera: rng.integers(0, 1800, (240, 320), dtype=np.uint16) for camera in CAMERAS},
        "state": np.linspace(-0.3, 0.3, 14, dtype=np.float32),
        "prompt": "pick up the cup",
    }
    reference = RobotwinPolicy(
        args.source, device=args.device, num_inference_steps=args.num_inference_steps, seed=42
    )
    expected = torch.from_numpy(reference.infer(observation)["actions"]).clone()
    del reference
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    config = SeGoWAMConfig.from_pretrained(args.native)
    config.device = args.device
    config.num_inference_steps = args.num_inference_steps
    policy = SeGoWAMPolicy.from_pretrained(args.native, config=config)
    # Source resizes RGB and denormalizes actions on CPU; reproduce those operations exactly.
    processor_config = SeGoWAMConfig(device="cpu")
    pre, post = make_pre_post_processors(processor_config, pretrained_path=args.native)
    batch = {"observation.state": torch.from_numpy(observation["state"]), "task": observation["prompt"]}
    for camera in CAMERAS:
        batch[f"observation.images.{camera}"] = (
            torch.from_numpy(observation["images"][camera]).permute(2, 0, 1).float() / 255
        )
        batch[f"observation.depth.{camera}"] = torch.from_numpy(observation["depths_mm"][camera]).float()[
            None
        ]
    prepared = pre(batch)
    actual = post(policy.predict_action_chunk(prepared).cpu())[0]
    max_error = (actual - expected).abs().max().item()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    roundtrip_error = None
    if args.roundtrip_output is not None:
        if args.roundtrip_output.exists():
            raise FileExistsError(args.roundtrip_output)
        for _ in range(3):
            policy.update()
        policy.save_pretrained(args.roundtrip_output)
        pre.save_pretrained(args.roundtrip_output)
        post.save_pretrained(args.roundtrip_output)
        del policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        restored = SeGoWAMPolicy.from_pretrained(args.roundtrip_output)
        assert restored.model.video_expert.moe_router.aux_step.item() == 3
        restored_pre, restored_post = make_pre_post_processors(
            processor_config, pretrained_path=args.roundtrip_output
        )
        restored_actions = restored_post(restored.predict_action_chunk(restored_pre(batch)).cpu())[0]
        torch.testing.assert_close(restored_actions, actual, atol=0, rtol=0)
        roundtrip_error = (restored_actions - actual).abs().max().item()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "passed": True,
                "max_absolute_action_error": max_error,
                "save_reload_max_absolute_error": roundtrip_error,
                "save_reload_moe_optimizer_step": 3 if args.roundtrip_output is not None else None,
                "shape": list(actual.shape),
                "seed": 42,
                "num_inference_steps": args.num_inference_steps,
                "torch_version": torch.__version__,
                "device": args.device,
                "source": str(args.source),
                "native": str(args.native),
                "scope": "synthetic observation agreement; not a benchmark rollout",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

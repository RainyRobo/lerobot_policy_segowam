"""Infer an action chunk from an explicitly supplied real LeRobotDataset frame."""

import argparse
import json
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins

from lerobot_policy_segowam import SeGoWAMConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/segowam-rgbd")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    register_third_party_plugins()
    dataset = LeRobotDataset(args.repo_id, root=args.dataset_root)
    config = SeGoWAMConfig.from_pretrained(args.checkpoint)
    config.device = args.device
    config.pretrained_path = args.checkpoint
    policy = make_policy(config, ds_meta=dataset.meta)
    processor_config = SeGoWAMConfig(device="cpu")
    pre, post = make_pre_post_processors(processor_config, pretrained_path=args.checkpoint)
    with torch.inference_mode():
        actions = post(policy.predict_action_chunk(pre(dataset[args.frame])).cpu())
    if actions.shape != (1, 32, 14) or not torch.isfinite(actions).all():
        raise AssertionError("Expected a finite [1,32,14] action chunk")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(actions, args.output)
    result = {
        "passed": True,
        "shape": list(actions.shape),
        "finite": True,
        "checkpoint": str(args.checkpoint),
        "frame": args.frame,
        "dataset_root": str(args.dataset_root),
        "device": args.device,
        "scope": "fresh-process real-observation inference; not a simulator rollout",
    }
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()

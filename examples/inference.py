"""Predict one action chunk from a frame of a converted LeRobot RGB-D dataset.

`--checkpoint` accepts a Hub repo ID, a local checkpoint or a LoRA checkpoint
saved by `examples/finetune.sh`.
"""

import argparse
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins

from lerobot_policy_segowam import SeGoWAMConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, help="Optionally save the actions as a .pt file")
    args = parser.parse_args()

    register_third_party_plugins()
    dataset = LeRobotDataset("local/segowam-rgbd", root=args.dataset_root)
    config = SeGoWAMConfig.from_pretrained(args.checkpoint)
    config.device = args.device
    config.pretrained_path = args.checkpoint
    policy = make_policy(config, ds_meta=dataset.meta)
    pre, post = make_pre_post_processors(SeGoWAMConfig(device="cpu"), pretrained_path=args.checkpoint)
    with torch.inference_mode():
        actions = post(policy.predict_action_chunk(pre(dataset[args.frame])).cpu())
    print(f"actions {tuple(actions.shape)}, first step: {actions[0, 0].tolist()}")
    if args.output is not None:
        torch.save(actions, args.output)


if __name__ == "__main__":
    main()

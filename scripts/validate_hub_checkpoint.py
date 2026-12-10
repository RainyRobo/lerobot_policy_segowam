"""Validate public Hub loading through the inherited loader and real RGB-D inference."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from huggingface_hub import HfApi, constants
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

from lerobot_policy_segowam import SeGoWAMConfig, SeGoWAMPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-repo-id", default="local/segowam-rgbd")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actions-output", type=Path, help="Save actions for cross-version comparison")
    parser.add_argument(
        "--reuse-weight",
        type=Path,
        help="Optional validated local weight to hardlink into the standard Hub cache",
    )
    args = parser.parse_args()
    info = HfApi(token=False).model_info(args.repo_id, revision=args.revision, files_metadata=True)
    if info.private:
        raise AssertionError("The checkpoint must be publicly readable")
    weights = next(item for item in info.siblings if item.rfilename == "model.safetensors")
    sha256 = weights.lfs.sha256
    if args.reuse_weight is not None:
        with args.reuse_weight.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != sha256:
            raise AssertionError("Cached weights differ from the public Hub SHA-256")
        cache = Path(constants.HF_HUB_CACHE) / ("models--" + args.repo_id.replace("/", "--"))
        blob = cache / "blobs" / sha256
        blob.parent.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            os.link(args.reuse_weight, blob)
        snapshot = cache / "snapshots" / info.sha / "model.safetensors"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            snapshot.symlink_to("../../blobs/" + sha256)
    config = SeGoWAMConfig.from_pretrained(args.repo_id, revision=info.sha, token=False)
    config.device = args.device
    policy = SeGoWAMPolicy.from_pretrained(
        args.repo_id, config=config, revision=info.sha, token=False, strict=True
    )
    pre, post = make_pre_post_processors(
        SeGoWAMConfig(device="cpu"), pretrained_path=args.repo_id, revision=info.sha
    )
    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root)
    with torch.inference_mode():
        actions = post(policy.predict_action_chunk(pre(dataset[0])).cpu())
    if actions.shape != (1, 32, 14) or not torch.isfinite(actions).all():
        raise AssertionError("Expected finite [1,32,14] actions")
    if args.actions_output is not None:
        args.actions_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(actions, args.actions_output)
    result = {
        "passed": True,
        "repo_id": args.repo_id,
        "revision": info.sha,
        "public_unauthenticated_read": True,
        "strict_standard_loading": True,
        "model_sha256": sha256,
        "cached_weight_reused": args.reuse_weight is not None,
        "config_and_processors": "retrieved from the public Hub revision",
        "shape": list(actions.shape),
        "finite": True,
        "scope": "real-observation inference; not a simulator rollout",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

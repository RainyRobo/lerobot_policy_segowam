"""Verify every original tensor against its converted state_dict entry."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from lerobot_policy_segowam.convert_checkpoint import native_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = 0
    with (
        safe_open(str(args.source / "model.safetensors"), framework="pt") as source,
        safe_open(str(args.native / "model.safetensors"), framework="pt") as native,
    ):
        for key in source.keys():
            expected, actual = source.get_tensor(key), native.get_tensor(native_key(key))
            if expected.dtype != actual.dtype or not torch.equal(expected, actual):
                raise AssertionError(f"Tensor differs: {key}")
            count += 1
    result = {"passed": True, "source_tensor_count": count, "comparison": "exact values, shapes and dtypes"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()

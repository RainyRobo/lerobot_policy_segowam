"""Check that every original tensor survives checkpoint conversion unchanged."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open

from lerobot_policy_segowam.convert_checkpoint import native_key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original checkpoint directory")
    parser.add_argument("--native", type=Path, required=True, help="Converted checkpoint directory")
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
    print(f"{count} tensors identical")


if __name__ == "__main__":
    main()

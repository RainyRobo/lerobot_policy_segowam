"""Check that a saved one-step LoRA artifact contains finite, updated adapters."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = load_file(args.checkpoint / "adapter_model.safetensors")
    weights = [value for key, value in state.items() if "lora_B" in key]
    if not weights or not all(torch.isfinite(value).all() and value.count_nonzero() > 0 for value in weights):
        raise AssertionError("Expected finite nonzero LoRA B weights after the optimizer step")
    result = {
        "passed": True,
        "lora_b_tensors": len(weights),
        "all_updated_from_zero": True,
        "maximum_absolute_lora_b": max(value.abs().max().item() for value in weights),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()

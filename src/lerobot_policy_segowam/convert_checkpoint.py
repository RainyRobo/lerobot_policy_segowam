"""Convert an original SeGo-WAM checkpoint into a LeRobot policy checkpoint."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from .configuration_segowam import SeGoWAMConfig
from .processor_segowam import checkpoint_statistics, make_segowam_pre_post_processors


def native_key(key: str) -> str:
    return "model." + key.replace("mot.mixtures.video.", "video_expert.").replace(
        "mot.mixtures.action.", "action_expert."
    )


def convert_checkpoint(
    source: Path, output: Path, *, depth_vae: Path, source_revision: str | None = None
) -> dict:
    from ._model.models.geometry.depth_vae import read_depth_vae
    from ._model.models.wan22.wam import create_from_config

    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    tokenizer = AutoTokenizer.from_pretrained(source / "tokenizer", local_files_only=True)
    backend = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    config = SeGoWAMConfig(
        device="cpu",
        tokenizer_size=len(backend),
        tokenizer={
            "special_tokens": tokenizer.special_tokens_map,
            "seq_len": 128,
        },
    )
    model = create_from_config(config.model_config, device="meta", dtype=config.dtype)
    expected = {"model." + key: value for key, value in model.state_dict().items()}
    expected["_tokenizer_backend"] = torch.empty(len(backend), dtype=torch.uint8, device="meta")
    tensors, inventory = {"_tokenizer_backend": torch.frombuffer(bytearray(backend), dtype=torch.uint8)}, []
    with safe_open(str(source / "model.safetensors"), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            target, tensor = native_key(key), handle.get_tensor(key)
            if target not in expected or tensor.shape != expected[target].shape or target in tensors:
                raise ValueError(f"Unexpected, duplicated or incompatible source tensor: {key}")
            tensors[target] = tensor
            inventory.append(
                {"source": key, "native": target, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            )
    depth_state, mean, std = read_depth_vae(depth_vae)
    for key, value in depth_state.items():
        if key not in {"latent_mean", "latent_std", "latent_stats_ready"}:
            tensors[f"model.depth_vae.model.{key}"] = value
    tensors.update({"model.depth_vae.mean": mean, "model.depth_vae.std": std})
    for key, value in expected.items():
        if key.rsplit(".", 1)[-1] in {"aux_step", "moe_aux_step"}:
            tensors[key] = torch.zeros_like(value, device="cpu")
    if set(tensors) != set(expected):
        raise ValueError(
            f"Native inventory differs: missing={set(expected) - set(tensors)}, extra={set(tensors) - set(expected)}"
        )
    if any(value.shape != expected[key].shape for key, value in tensors.items()):
        raise ValueError("Native tensor shape mismatch")
    with depth_vae.open("rb") as handle:
        depth_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "source_revision": source_revision,
        "source_code_revision": "40ef914a7bfdb8650bc19629f05e3a1266daa83b",
        "source_tensor_count": len(inventory),
        "native_tensor_count": len(tensors),
        "depth_vae_sha256": depth_hash,
        "tensor_conversion": "keys renamed; dtypes and values unchanged",
        "inventory": inventory,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        directory = Path(temporary) / "checkpoint"
        directory.mkdir()
        vendor = Path(__file__).parent / "_model"
        for notice in vendor.rglob("*"):
            if notice.is_file() and (
                notice.name.startswith(("LICENSE", "NOTICE")) or notice.name == "FastWAM-MIT.txt"
            ):
                target = directory / "licenses" / notice.relative_to(vendor)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(notice, target)
        config._save_pretrained(directory)
        save_file(tensors, str(directory / "model.safetensors"))
        pre, post = make_segowam_pre_post_processors(
            config, checkpoint_statistics(json.loads((source / "statistics.json").read_text()))
        )
        pre.save_pretrained(directory)
        post.save_pretrained(directory)
        (directory / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
        directory.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="New converted checkpoint directory")
    parser.add_argument("--depth-vae", type=Path, required=True, help="PrismWAM depth_vae.pt")
    parser.add_argument("--source-revision", help="Hub revision of the original checkpoint, for provenance")
    args = parser.parse_args()
    report = convert_checkpoint(
        args.source, args.output, depth_vae=args.depth_vae, source_revision=args.source_revision
    )
    print(json.dumps({key: value for key, value in report.items() if key != "inventory"}, indent=2))


if __name__ == "__main__":
    main()

# Checkpoints

## Published RoboTwin base

Repo ID: `Algorineko/SeGo-WAM-LeRobot-RoboTwin`. This is the full converted
Clean2Random base, including the frozen Depth VAE and processors, not a LoRA
adapter. Install this policy package and use the [standard Hub loading example](../README.md#load-the-published-checkpoint).
No new model loader or runtime conversion is required.

The repository includes config, model.safetensors, processors and their tensor
state, conversion.json, component notices, validation evidence and SHA256SUMS.

## Reproduce the conversion

The prototype bundle is incompatible with the plugin's standard state_dict
layout. Convert the original released bundle explicitly; do not point the plugin
at the original research checkpoint directly.

```bash
segowam-convert-checkpoint \
  --source /path/to/source/RoboTwin \
  --depth-vae /path/to/PrismWAM/init/depth_vae.pt \
  --source-revision 8abd22e211524d5fb6de2c891039031d9926cb1b \
  --output /path/to/plugin/RoboTwin
```

The source directory must contain model.safetensors, statistics.json and the
original tokenizer directory. Download assets explicitly before conversion:

```bash
hf download RainyBot/SeGo-WAM --revision 8abd22e211524d5fb6de2c891039031d9926cb1b --include 'RoboTwin/**' --local-dir /path/to/source
hf download THUSI-Lab/PrismWAM --revision da65309b70cafa1149840bea0030a574dbf5265f --include init/depth_vae.pt --local-dir /path/to/PrismWAM
```

Conversion validates and renames all 2,449 original tensor keys into the ordinary
PyTorch module tree without changing values or dtypes. It includes the explicit
local Prism depth tensors and persistent training counters. A conversion.json
inventory records the mapping and depth checksum. The tokenizer backend is a persistent uint8 buffer; its length and
special token settings are embedded in config.json so the default loader needs
no auxiliary asset fetches. Processors store the original action/state moments,
including the source's effective std + 1e-8 scale. Fine-tuning retains these moments.

`SeGoWAMPolicy` inherits `from_pretrained`, `_save_pretrained` and the default
weight loaders without overriding them. Standard save_pretrained serializes all
registered modules, frozen encoders and MoE counters. Save both processors as
usual. Generic Hub download behavior occurs only in the standard explicit
from_pretrained call; model construction, forward and inference do not fetch
assets or consult environment variables.

Read [asset licensing](../THIRD_PARTY_NOTICES.md) before publishing converted
weights. The publishing team confirmed component redistribution authorization for the
combined release on 2026-12-10; component-specific terms remain in force.

## Public Hub verification

```bash
python scripts/validate_hub_checkpoint.py \
  --repo-id Algorineko/SeGo-WAM-LeRobot-RoboTwin \
  --revision f7afe78b9c576184f4007679d9f0b8aaa27bc292 \
  --dataset-root /path/to/lerobot-rgbd --device cuda:0 \
  --output /path/to/hub-validation.json
```

By default, the standard Hub loader downloads weights into its ordinary cache.
For an existing identical local weight on the same filesystem, the optional
`--reuse-weight` argument verifies the full SHA-256 against public remote
metadata and hardlinks it into that cache. Config and processors still resolve
from the requested public Hub revision; no loader monkey patch is used.

Full model SHA-256:
`960016cca8fac770cb7f11e9339f64b5ca47c4ac863b8df7c67c61c2f7ef8251`.
See the model repository's SHA256SUMS and release_manifest.json for all files.

# Checkpoints

## Published RoboTwin checkpoints

| Model | Source directory | Hub repo | Verified revision |
| --- | --- | --- | --- |
| RoboTwin-Clean2Random | `RoboTwin/` | [RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random) | `a162f63211879c389cc191a1297fb33be5fd068d` |
| RoboTwin-Full | `RoboTwin-Full/` | [RainyBot/SeGo-WAM-LeRobot-RoboTwin-Full](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Full) | `4dfe5f208706c3a3fd5841127ef266541e59257a` |

Both are full converted bases with the frozen Depth VAE and their respective
tokenizer and normalization statistics. Use the [standard Hub loading example](../README.md#quick-start).
Each repository includes model and processor state, the conversion inventory,
source manifest, component notices, and SHA256SUMS.

## Reproduce the conversion

The prototype bundle is incompatible with the plugin's standard state_dict
layout. Convert the original released bundle explicitly; do not point the plugin
at the original research checkpoint directly.

```bash
bundle=RoboTwin  # or RoboTwin-Full
segowam-convert-checkpoint \
  --source /path/to/source/"$bundle" \
  --depth-vae /path/to/PrismWAM/init/depth_vae.pt \
  --source-revision 8abd22e211524d5fb6de2c891039031d9926cb1b \
  --output /path/to/plugin/"$bundle"
```

The source directory must contain model.safetensors, statistics.json and the
original tokenizer directory. Download assets explicitly before conversion:

```bash
hf download RainyBot/SeGo-WAM --revision 8abd22e211524d5fb6de2c891039031d9926cb1b --include 'RoboTwin/**' 'RoboTwin-Full/**' --local-dir /path/to/source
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
  --repo-id RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random \
  --revision a162f63211879c389cc191a1297fb33be5fd068d \
  --dataset-root /path/to/lerobot-rgbd --device cuda:0 \
  --output /path/to/clean2random-hub-validation.json

python scripts/validate_hub_checkpoint.py \
  --repo-id RainyBot/SeGo-WAM-LeRobot-RoboTwin-Full \
  --revision 4dfe5f208706c3a3fd5841127ef266541e59257a \
  --dataset-root /path/to/lerobot-rgbd --device cuda:0 \
  --output /path/to/full-hub-validation.json
```

By default, the standard Hub loader downloads weights into its ordinary cache.
For an existing identical local weight on the same filesystem, the optional
`--reuse-weight` argument verifies the full SHA-256 against public remote
metadata and hardlinks it into that cache. Config and processors still resolve
from the requested public Hub revision; no loader monkey patch is used.

Weight SHA-256 at the verified revisions:

| Model | `model.safetensors` SHA-256 |
| --- | --- |
| RoboTwin-Clean2Random | `960016cca8fac770cb7f11e9339f64b5ca47c4ac863b8df7c67c61c2f7ef8251` |
| RoboTwin-Full | `f644f990ed61970892acd83298836996e7ce1d87974667ae817b22fdd3a6058b` |

For each checkpoint, all 2,449 mapped source tensors match exactly. On a fixed
synthetic observation, the maximum absolute action error against the original
implementation was 0.0 with seed 42 and 10 inference steps. See each model
repository's `release_manifest.json` for the source and local validation details.

Both revisions passed anonymous Hub access, strict policy loading, and
inference on the same converted RoboTwin RGB-D frame. Each produced finite
actions with shape `[1, 32, 14]`. The weights were reused after SHA-256
verification. Config and processors came from the new Hub revisions.

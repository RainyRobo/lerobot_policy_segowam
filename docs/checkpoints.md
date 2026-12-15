# Converting original checkpoints

The released checkpoints on the Hub are already converted. This page is only
needed to rebuild them from the original SeGo-WAM weights.

Download the original weights and the depth VAE:

```bash
hf download RainyBot/SeGo-WAM --revision 8abd22e211524d5fb6de2c891039031d9926cb1b \
  --include 'RoboTwin/**' 'RoboTwin-Full/**' --local-dir /path/to/source
hf download THUSI-Lab/PrismWAM --revision da65309b70cafa1149840bea0030a574dbf5265f \
  --include init/depth_vae.pt --local-dir /path/to/PrismWAM
```

Convert one bundle (`RoboTwin` for Clean2Random, `RoboTwin-Full` for Full):

```bash
segowam-convert-checkpoint \
  --source /path/to/source/RoboTwin \
  --depth-vae /path/to/PrismWAM/init/depth_vae.pt \
  --source-revision 8abd22e211524d5fb6de2c891039031d9926cb1b \
  --output /path/to/converted/RoboTwin
```

The converter renames the 2,449 original tensors into the policy's module tree
without changing values or dtypes, adds the depth VAE and the tokenizer, and
writes processors that carry the original state and action statistics. The
result loads with `SeGoWAMPolicy.from_pretrained` and needs no further downloads.

Verify the conversion:

```bash
python scripts/validate_checkpoint.py \
  --source /path/to/source/RoboTwin --native /path/to/converted/RoboTwin
python scripts/compare_with_original.py --reference-repo /path/to/SeGo-WAM \
  --source /path/to/source/RoboTwin --native /path/to/converted/RoboTwin
```

The first checks that every tensor is identical; the second checks that the
converted policy reproduces the original implementation's actions on a fixed
input. Weights redistributed after conversion remain subject to the component
licenses in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

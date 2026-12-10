# Migration audit

The in-tree prototype is preserved at `Algorineko/lerobot`, commit
`c880c50c3287feffbe41bffd4a2678a3f74c14a9`. Its base is unmodified upstream
`3ac057e58c993a2def47275c3aed4ae58bf676d6` (0.7.1 development version).

The 79-file diff comprises the policy and vendored model, one config import,
optional dependency and package data declarations, tests, docs and uv.lock.
No changes were made to the trainer, dataset, processor core, or policy factory.
The plugin uses the existing factory and automatic package discovery.

Implementation order:
1. Move policy, processors, original model and tests into a src-layout plugin.
2. Register frozen encoders and depth VAE in the ordinary PyTorch module tree;
   remove policy save/load overrides and runtime asset resolution. Store normalization
   in processors and the tokenizer backend as a persistent buffer.
3. Explicitly convert released source weights and local depth VAE into native
   state_dict keys, retaining values, dtypes and original attribution.
4. Verify discovery and trainer integration against the pristine upstream base,
   wheel installation, tensor inventory, inference and standard persistence.
5. Validate actual RGB-D dataset fine-tuning where data and hardware permit.
   Record unmet acceptance criteria honestly before release.

No monkey patches, in-tree registration imports, or original repository edits.

## Serialization decision

The original safetensors inventory omits the depth codec and optimizer-step
counters; two frozen networks also bypass module registration. The plugin
registers those networks and keeps MoT as a non-owning alias of its registered
experts to avoid duplicate parameter trees. Source container names map to native
keys during explicit conversion, with no numeric conversion. The tokenizer
backend is a uint8 buffer so the standard checkpoint includes it without a
large config, temporary files or a model-side asset loader. Special token
settings and backend length are ordinary config fields.

No policy save/load overrides remain. Source-style tensor utilities are retained
only for legacy inventory regression tests, not the runtime persistence path.

## Reuse and vendoring

LeRobot supplies config parsing, discovery, processors, dataset sampling, trainer,
optimizers, PEFT and persistence. Transformers/tokenizers supply tokenization;
PyTorch/torchvision supply tensor kernels and image resizing. The existing
SeGo-WAM/Wan/S-VAE/DINO implementation is retained to preserve published tensor
structure and preprocessing. Replacing it with a differently structured model
would require a separate numerical-equivalence audit. Ruff formats all vendored
Python and checks correctness rules; upstream annotation/style and re-export
imports have scoped exceptions. The legacy Wan asset downloader was removed.

## Released-version follow-up

The development baseline above is retained unchanged. The second plugin commit
targets official `lerobot==0.7.0`; see the
[v0.7.0 compatibility report](compatibility-v0.7.0.md). Its runtime change only
removes an unsupported processor-loader keyword. Model computation, tensor
mapping and the public checkpoint format remain unchanged.

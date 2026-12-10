# Validation

The current release target is **LeRobot v0.7.0**: 23 plugin tests and 54 selected
release-core regressions pass; strict public Hub loading, exact cross-version
actions and the real-data LoRA train/save/reload/inference loop pass. See the
[stable compatibility report](compatibility-v0.7.0.md) for new checks and
[release preparation](release-v0.1.0.md). The following section records the
preserved development baseline; its test counts refer to that baseline.

## Development baseline

Compatibility target: pristine upstream LeRobot commit
`3ac057e58c993a2def47275c3aed4ae58bf676d6` (0.7.1), Python 3.12.16,
PyTorch 2.10.0+cu128. The old in-tree branch is not installed in the verification
interpreter. CUDA work uses GPU 1 of a modified 48 GB RTX 4090 host.

## Executed

- 23 plugin CPU tests and 84 related pristine-core regression tests pass (107 total). Plugin checks cover: package-prefix discovery in a fresh process, dynamic factory
  resolution, exact source normalization (including zero std), depth units,
  queue reset, RGB-D temporal sampling and episode masks, four-stream original
  architecture gradients, optimizer updates, actual Accelerate gradient
  accumulation with LeRobot update_policy, inherited standard serialization,
  frozen encoders and persistent router counters, explicit HDF5 conversion.
- The same 23 tests pass from outside the repository against the installed plugin
  wheel and pristine LeRobot wheel. The isolated interpreter shares already
  installed dependency files to conserve disk; neither project uses an editable
  source import there. A further clean environment installed both projects and
  resolved its dependencies without sharing site-packages; the same 23 tests pass there.
- wheel/sdist build successfully and contain all 8 vendored license/notice files.
- Ruff and all configured pre-commit hooks pass locally. GitHub Actions runs a fresh installation, lint, tests and builds on each push;
  consult the workflow for the latest remote status.
- The converted checkpoint contains 2,649 entries: the original 2,449 tensors,
  explicit frozen depth codec tensors, counters and tokenizer backend buffer.
  All original tensors compare exactly in shape, dtype and values after mapping.
- A real public RGB-D RoboTwin episode was downloaded and converted to a regular
  LeRobotDataset. Source: `JackLiu0406/RoboTwin2.0-Depth`, revision
  `40f9ed7639ddc66d762550a12994efadab8829e1`, file
  `click_bell/aloha-agilex_randomized_500/episode403.hdf5` (76 recorded frames).
  The converter yields 75 next-target samples. Three RGB and native uint16 depth
  streams remain aligned at 240x320. Instruction `Click the bell.` and FPS=30
  were explicitly selected for this smoke experiment, not read from recording
  metadata. This is simulator demonstration data, not real-world robot capture.

## Reproducible commands

```bash
OMP_NUM_THREADS=2 pytest -q
python scripts/validate_checkpoint.py --source /path/to/source/RoboTwin \
  --native /path/to/plugin/RoboTwin --output /path/to/tensors.json
python examples/compare_with_original.py --reference-repo /path/to/SeGo-WAM \
  --source /path/to/source/RoboTwin --native /path/to/plugin/RoboTwin \
  --device cuda:1 --output /path/to/agreement.json \
  --roundtrip-output /path/to/roundtrip
SEGOWAM_GPU=1 bash examples/finetune.sh /path/to/plugin/RoboTwin /path/to/lerobot-rgbd /path/to/output
```

The original research comparator may require its own `DEPTH_DVAE_WEIGHTS` setting;
this is a reference-code requirement, not a plugin runtime dependency.
Source tensor validation and synthetic action agreement do not measure policy
success, robustness or fine-tuning convergence.

## Full-model and real-data validation

Full-model synthetic action comparison and standard save/reload passed: both
maximum absolute errors are **0.0** for a 32x14 chunk, seed 42 and 10 denoising
steps on CUDA:1. MoE optimizer counter 3 is preserved across reload. The comparison
script loads source and plugin models sequentially. A one-step real-data CLI LoRA fine-tune completed on physical GPU 1
(`CUDA_VISIBLE_DEVICES=1`, logical `cuda:0`): loss **1.699**, 1,474,560
trainable parameters, peak trainer-reported GPU allocation **30.26 GiB**,
about 1.9 seconds for the optimization iteration (model loading is additional).
All 90 LoRA B matrices changed from zero and remain finite; maximum absolute
LoRA B value is 9.980497998185456e-05. Standard LeRobot saved the adapter,
processors, optimizer, RNG and training-step state. A fresh process using the installed plugin and pristine LeRobot wheels loaded
this adapter through make_policy and produced finite **[1,32,14]** actions from
real dataset frame 0. The complete train/save/reload/inference smoke loop passed.

The complete base is publicly available at
[Algorineko/SeGo-WAM-LeRobot-RoboTwin](https://huggingface.co/Algorineko/SeGo-WAM-LeRobot-RoboTwin).
The publishing team confirmed component redistribution authorization on 2026-12-10.
All source component notices are included, with no blanket relicensing of the
PrismWAM depth VAE. The initial remote weight SHA-256 matches the local release.
Unauthenticated public Hub loading at revision
`f7afe78b9c576184f4007679d9f0b8aaa27bc292` passes the inherited
`from_pretrained(strict=True)` path and produces finite [1,32,14] actions on
a real RGB-D observation. Config and processors are retrieved from that Hub
revision. The 30.59 GB weight is reused through the standard Hub cache after
matching its full local SHA-256 against remote LFS metadata, conserving disk;
this is not a second full network download of the weights.
PyPI publication, a code release tag and an issue comment have not been made. No benchmark rollouts,
full-parameter large-model training, scratch training, FSDP, RTC or asynchronous
rollout validation is claimed.

## PEFT scope

The smoke run updates only action-attention LoRA matrices; it does not validate
large-model full-parameter training or convergence. Adapter-only checkpoints
reference their base checkpoint and are not self-contained full-model exports.
The generic PEFT adapter serializer omits non-adapter router-counter buffers;
exact MoE warmup continuation from adapter-only checkpoints is not validated.
Full native model save/reload preserves the persistent counter, as tested.
Do not treat the LoRA smoke recipe as a validated exact-resume recipe.

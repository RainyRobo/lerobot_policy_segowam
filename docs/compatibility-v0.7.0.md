# LeRobot v0.7.0 compatibility

Target: official PyPI `lerobot==0.7.0`, Python 3.12.16, PyTorch 2.10.0
(CPU for unit tests, cu128 for full-model GPU checks). Two newly created virtual
environments resolve released packages independently; neither shares
site-packages with the historical development environment. Installed plugin
wheels are used for the release checks. No LeRobot Core file or model computation
is changed.

## Baseline and minimal change

The previously verified development baseline is plugin commit
`9ee1e189670da34c1d6b5fb151ab71978fbdcdcb`, retained on local branch
`baseline/dev-lerobot-3ac057e5`, targeting LeRobot
`3ac057e58c993a2def47275c3aed4ae58bf676d6`.
Historical results remain in `validation_results.json` and the development
baseline section of `validation.md`.

The v0.7.0 `load_pretrained_policy_processors` function does not accept the newer
`trust_remote_code` keyword. Remove that keyword from the plugin's processor
hook. No custom code execution is required for these registered native pipeline
steps. The rest of the configuration, policy, dataset and trainer boundaries
work through existing public plugin hooks. Pin all LeRobot extras to 0.7.0.
There are no Core patches, monkey patches, or checkpoint format changes.

## Checks

| Boundary | Executed check |
| --- | --- |
| Discovery / Config | Fresh-process package-prefix discovery; registered config and temporal indices |
| Policy | Four original losses and gradients on small architecture instances; action queue/reset |
| Processor | Depth units, source normalization, pretrained pipeline restoration |
| Dataset | RGB-D HDF5 conversion, temporal sampling, state indices and episode padding |
| Trainer | Actual upstream `update_policy`, accumulation and optimizer/router update gating |
| Serialization | Inherited strict save/load; frozen encoders, tokenizer and router counter |
| PEFT | Adapter/base revision separation in upstream regressions; full-model smoke below |

Plugin tests: **23 passed** from source development install, and **23 passed**
after installing the built wheel. Selected regressions from the actual v0.7.0
tag (`410c095eacc0011d998a73383eb94abed2715af0`): **54 passed**, using the
installed official release rather than the source tree. Selection: `test_factory_peft_revision.py`,
`test_factory_dataset_feature_hook.py`, `test_language_processor_factory.py`,
`test_lerobot_train_overflow_gating.py`, and
`test_lerobot_train_batch_preprocessing.py`. This is a targeted regression set,
not the entire upstream suite. The historical dev suite has a different count.

Full public Hub loading through inherited `from_pretrained(strict=True)` and
native processor restoration passes at revision
`13e5aef55229bc425a88ff64aeb6202206b58135`. The same real RGB-D input produces
**bitwise identical** finite `[1,32,14]` actions in the preserved development
wheel environment and the independent v0.7.0 wheel environment: maximum absolute
error **0.0** (seed 42, 10 denoising steps). Public config/processors are fetched
normally; the existing weight cache is reused. The baseline run rechecked the
full local weight SHA-256 against unauthenticated remote LFS metadata before
reuse. No second 30.59 GB download is claimed.

Real-data CLI LoRA training and saving passed: one optimizer step on the same
75-sample RoboTwin episode, loss **1.699**, **1,474,560** trainable parameters,
trainer peak allocation **30.26 GiB**. All **90** LoRA B matrices changed from
zero and remain finite (maximum absolute value `9.979936294257641e-05`). Native
LeRobot saved the adapter, config, processors, optimizer, RNG and step state.
The run uses the local standard Hub snapshot of the fixed revision above;
the saved adapter references that local base path and is not a portable,
self-contained model. A fresh process successfully reloads the adapter through
standard `make_policy`, restores saved processors, and produces finite
**[1,32,14]** actions from dataset frame 0. The complete train/save/reload/
inference smoke loop passes.
Machine-readable results are in `compatibility-v0.7.0.json`.

On this host, the installed TorchCodec native library cannot load; unmodified
LeRobot falls back to the released PyAV decoder. The RGB-D smoke dataset stores
images rather than video. TorchCodec video decoding is outside this validation;
this fallback does not require a Core patch.

## Reproduce

From the plugin checkout:

```bash
uv venv --python 3.12
source .venv/bin/activate
# GPU environment; use /whl/cpu instead for CPU tests.
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install '.[data,training,peft,test,dev]'
OMP_NUM_THREADS=2 pytest -q
uv pip check
python scripts/validate_hub_checkpoint.py \
  --repo-id Algorineko/SeGo-WAM-LeRobot-RoboTwin \
  --revision 13e5aef55229bc425a88ff64aeb6202206b58135 \
  --dataset-root /path/to/real-dataset --device cuda:0 \
  --output /path/to/hub-check.json --actions-output /path/to/base-actions.pt
SEGOWAM_GPU=1 bash examples/finetune.sh \
  Algorineko/SeGo-WAM-LeRobot-RoboTwin /path/to/real-dataset /path/to/train-output
CUDA_VISIBLE_DEVICES=1 python examples/inference.py \
  --checkpoint /path/to/train-output/checkpoints/000001/pretrained_model \
  --dataset-root /path/to/real-dataset --output /path/to/adapter-actions.pt
```

The Hub validator can optionally reuse an existing weight with `--reuse-weight`;
it checks the full SHA-256 against public remote metadata before placing the
file in the normal cache. No new checkpoint conversion or upload is necessary.
To pin the training base revision too, use a standard local Hub snapshot at the
revision above instead of the mutable Repo ID. All full-model runs here use
physical GPU 1, with `CUDA_VISIBLE_DEVICES=1` and logical `cuda:0`.

## Scope and release preparation

The public 30.59 GB base remains unchanged. No simulator benchmark, full-model
large-scale training, or convergence is claimed. The real-data smoke uses a
RoboTwin simulator demonstration, not real-world capture; its instruction and
30 FPS were explicitly selected. Adapter-only PEFT serialization does not save
the model's router counter, so exact router warmup resume remains unverified;
full native checkpoint serialization preserves that counter.

See [release preparation](release-v0.1.0.md). Wheel and source distribution are
prepared and pass `twine check`; nothing is published to GitHub Releases or PyPI.
The upstream documentation PR #5688 lists the community plugin and checks import
conventions. Its Core CI does not replace this plugin's numerical and training
checks. No new upstream limitation requiring an issue has been identified by
the completed checks.

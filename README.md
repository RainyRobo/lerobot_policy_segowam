# SeGo-WAM policy plugin for LeRobot

Independent community plugin for the released three-camera RoboTwin
[SeGo-WAM](https://github.com/RainyRobo/SeGo-WAM) checkpoint. Preserves the semantic,
geometry, appearance and action streams and the original four training losses.
It is not an official native LeRobot policy.

## Install

Python 3.12; the verified target is **unmodified LeRobot
`3ac057e58c993a2def47275c3aed4ae58bf676d6`** (0.7.1 development).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'lerobot[dataset] @ git+https://github.com/huggingface/lerobot.git@3ac057e58c993a2def47275c3aed4ae58bf676d6'
uv pip install -e '.[data,training,peft,test,dev]'
```

Use a suitable CUDA PyTorch build for the full checkpoint. No PyPI release is
available yet. The package automatically registers `--policy.type=segowam` when
installed; no modified LeRobot fork or registration edit is needed.

## Load the published checkpoint

The complete RoboTwin base checkpoint is available separately at
[Algorineko/SeGo-WAM-LeRobot-RoboTwin](https://huggingface.co/Algorineko/SeGo-WAM-LeRobot-RoboTwin).
Install the plugin, then load it with the standard LeRobot interface. End users
need no local source-weight conversion or separate Depth VAE download.

```python
from lerobot_policy_segowam import SeGoWAMConfig, SeGoWAMPolicy
from lerobot.policies.factory import make_pre_post_processors

repo_id = "Algorineko/SeGo-WAM-LeRobot-RoboTwin"
config = SeGoWAMConfig.from_pretrained(repo_id)
config.device = "cuda:0"
policy = SeGoWAMPolicy.from_pretrained(repo_id, config=config, strict=True)
# Match the source's CPU resizing and action denormalization.
pre, post = make_pre_post_processors(SeGoWAMConfig(device="cpu"), pretrained_path=repo_id)
# observation: task string, three RGB images [3,H,W] in [0,1],
# aligned depths [1,H,W] in mm, observation.state [14].
actions = post(policy.predict_action_chunk(pre(observation)).cpu())  # [1,32,14]
```

The converted model uses the inherited save/load implementation. Its ordinary
state_dict includes frozen encoders, Depth VAE, tokenizer backend and training
counters; saved processors retain the source normalization moments. It is the
original base model, not the one-step LoRA validation artifact. No model loading
code change is required to switch from a local directory to its Hub Repo ID.

For reproducible local conversion or tensor audits, see
[checkpoint provenance and conversion](docs/checkpoints.md).

## Dataset and fine-tuning

Features are `observation.images.{head_camera,left_camera,right_camera}`,
`observation.depth.{head_camera,left_camera,right_camera}`, `observation.state`
and `action`. Depth is raw millimeters by default (`depth_unit='m'` for meters);
RGB is float in [0,1]. State/action are 14-D absolute joint coordinates.
Training samples nine RGB-D frames at offsets 0,4,...,32, one current state and
32 actions, with episode-aware padding masks. Standard pipelines normalize
state/action using the released checkpoint moments.

```bash
segowam-convert-dataset --episodes /path/to/episode403.hdf5 \
  --output /path/to/lerobot-rgbd --task 'Click the bell.' --fps 30
SEGOWAM_GPU=1 bash examples/finetune.sh /path/to/plugin/RoboTwin /path/to/lerobot-rgbd /path/to/output
python examples/inference.py --checkpoint /path/to/plugin/RoboTwin \
  --dataset-root /path/to/lerobot-rgbd --output /path/to/actions.pt
```

The HDF5 converter requires native 240x320 RGB and uint16 millimeter depth. It
uses next-step absolute joint positions as targets and omits the final frame;
verify that convention and recording FPS for your source. Task text is explicit,
not inferred metadata. The fine-tuning example uses standard LeRobot LoRA on the
action attention projections to fit a single 48 GB GPU. It is an integration
smoke recipe, not the paper's full-parameter training recipe.

Full AdamW fine-tuning requires more than 48 GB: the 7.26B trainable parameters,
gradients and two optimizer moments alone need about 54 GiB at bf16, before
frozen encoders and activations. Four-stream full-parameter backward is covered
with small instances of the original architecture in CPU tests.

## Validation and scope

See [executed evidence and open release gates](docs/validation.md),
[migration audit](docs/migration.md), and [installation notes](docs/installation.md).

```bash
OMP_NUM_THREADS=2 pytest -q
ruff check . && ruff format --check .
uv build
```

No simulator benchmark success, training from scratch, FSDP, asynchronous rollout
or RTC support is claimed. Inline `select_action` and action chunks are supported.

## Licenses and attribution

Adapter: Apache-2.0. Vendored SeGo-WAM: MIT, with Wan/S-VAE/DINOv3 and FastWAM
terms preserved. Read [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Model and dataset assets are not included in the Python package. The publishing team confirmed redistribution authorization for the released
combined checkpoint. Original component terms remain applicable; this code
repository does not relicense those assets. See the [model card](docs/model_card.md).

Please cite the original [SeGo-WAM paper](https://arxiv.org/abs/2611.35609) and
follow its repository's citation instructions. Maintainer discussion:
[LeRobot #5679](https://github.com/huggingface/lerobot/issues/5679).

Implementation and test preparation used AI assistance. Publishing authors
remain responsible for code review, executed results and asset licensing.

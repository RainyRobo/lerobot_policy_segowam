<div align="center">

# SeGo-WAM × LeRobot

**SeGo-WAM: Does Action Need Appearance? Semantics and Geometry Suffice**

Yu Liu<sup>1,2</sup>, Jialiang Zhang<sup>1</sup>, Haitao Lin<sup>2</sup>, Ziyi Cai<sup>3</sup>, Yanqi Bao<sup>4</sup>,<br>Zhitong Huang<sup>5</sup>, He Zhang<sup>2</sup>, Shuo Wang<sup>3</sup>, Zipei Fan<sup>1</sup>, Jingbo Zhang<sup>2</sup>

<sup>1</sup> Jilin University &nbsp; <sup>2</sup> Tencent Robotics X &nbsp; <sup>3</sup> Tsinghua University &nbsp; <sup>4</sup> Horizon Robotics &nbsp; <sup>5</sup> Tencent ARC Lab

[Paper](https://arxiv.org/abs/2611.35609) · [Project page](https://rainyrobo.github.io/SeGo-WAM/) · [Original implementation](https://github.com/RainyRobo/SeGo-WAM) · [Checkpoints](#checkpoints)

[![CI](https://github.com/RainyRobo/lerobot_policy_segowam/actions/workflows/ci.yml/badge.svg)](https://github.com/RainyRobo/lerobot_policy_segowam/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.7.0-yellow)](https://huggingface.co/docs/lerobot/main/third_party_policies)

<img src="https://raw.githubusercontent.com/RainyRobo/SeGo-WAM/main/docs/assets/teaser.png" width="100%" alt="SeGo-WAM learns from RGB appearance and conditions actions on semantics and geometry.">

</div>

SeGo-WAM as a [LeRobot](https://huggingface.co/docs/lerobot/main/third_party_policies) policy. From three RGB-D views, a 14-dimensional joint state and a language instruction, it predicts the next 32 absolute joint positions. Once installed, LeRobot discovers it as `segowam`.

## Installation

Requires Python 3.12 and a CUDA build of PyTorch. Inference and LoRA fine-tuning are tested on a single 48 GB GPU.

```bash
git clone https://github.com/RainyRobo/lerobot_policy_segowam.git
cd lerobot_policy_segowam
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e '.[data,training,peft]'
```

For inference only, `uv pip install -e .` is enough. [`requirements-cu128.txt`](requirements-cu128.txt) pins the tested CUDA 12.8 environment.

## Quick start

Download a RoboTwin RGB-D demonstration and convert it to a LeRobot dataset:

```bash
hf download JackLiu0406/RoboTwin2.0-Depth --repo-type dataset \
  --revision 40f9ed7639ddc66d762550a12994efadab8829e1 \
  --include 'click_bell/aloha-agilex_randomized_500/episode403.hdf5' --local-dir data/source
segowam-convert-dataset \
  --episodes data/source/click_bell/aloha-agilex_randomized_500/episode403.hdf5 \
  --output data/lerobot-rgbd --task 'Click the bell.' --fps 30
```

Predict an action chunk from the first frame:

```python
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

from lerobot_policy_segowam import SeGoWAMConfig, SeGoWAMPolicy

repo = "RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random"
revision = "a162f63211879c389cc191a1297fb33be5fd068d"
config = SeGoWAMConfig.from_pretrained(repo, revision=revision)
config.device = "cuda"
policy = SeGoWAMPolicy.from_pretrained(repo, config=config, revision=revision, strict=True)
pre, post = make_pre_post_processors(SeGoWAMConfig(device="cpu"), pretrained_path=repo, revision=revision)

frame = LeRobotDataset("local/segowam-rgbd", root="data/lerobot-rgbd")[0]
with torch.inference_mode():
    actions = post(policy.predict_action_chunk(pre(frame)).cpu())
print(actions.shape)  # torch.Size([1, 32, 14])
```

Observations use channel-first RGB in [0, 1], depth in millimeters (set `config.depth_unit = "m"` for meters) and absolute joint positions; the checkpoint's processors handle normalization. For closed-loop control, call `policy.reset()` at the start of each episode and `policy.select_action(...)` at every step: it returns one `[1, 14]` action and replans after the 32-step chunk.

## Checkpoints

| Checkpoint | RoboTwin training data | Revision |
| --- | --- | --- |
| [RoboTwin-Clean2Random](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random) | Clean demonstrations | `a162f63211879c389cc191a1297fb33be5fd068d` |
| [RoboTwin-Full](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Full) | Clean and randomized demonstrations | `4dfe5f208706c3a3fd5841127ef266541e59257a` |

Each checkpoint (30.59 GB) is self-contained, including the depth VAE, tokenizer and processors, and reproduces the original implementation's actions exactly. To rebuild them from the original weights, see [converting checkpoints](docs/checkpoints.md).

## Fine-tuning

```bash
bash examples/finetune.sh RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random \
  data/lerobot-rgbd outputs/finetune --steps=20000 --save_freq=5000
python examples/inference.py --checkpoint outputs/finetune/checkpoints/last/pretrained_model \
  --dataset-root data/lerobot-rgbd
```

[`examples/finetune.sh`](examples/finetune.sh) runs `lerobot-train` with rank-4 LoRA on the action expert's attention; any `lerobot-train` option can be appended. Each sample pairs nine RGB-D frames at offsets 0, 4, …, 32 with the current state and the next 32 joint targets. Normalization statistics stay fixed to the checkpoint's.

## RoboTwin evaluation

[`examples/robotwin_env.py`](examples/robotwin_env.py) runs RoboTwin under `lerobot-eval` with the fixed seeds, instructions and scenes of the original protocol. See the [evaluation guide](docs/robotwin-evaluation.md) for setup and commands. Success rates are reported in the [paper](https://arxiv.org/abs/2611.35609).

## Limitations

Full-parameter fine-tuning at the released scale, training from scratch, FSDP, asynchronous inference and real-time chunking are not supported. LoRA checkpoints do not store the MoE router step counter, so it is not restored when resuming from one.

## License

The plugin is released under [Apache-2.0](LICENSE) and the vendored SeGo-WAM code under MIT. Model weights, datasets and third-party components keep their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{liu2026segowam,
  title   = {SeGo-WAM: Does Action Need Appearance? Semantics and Geometry Suffice},
  author  = {Liu, Yu and Zhang, Jialiang and Lin, Haitao and Cai, Ziyi and Bao, Yanqi and
             Huang, Zhitong and Zhang, He and Wang, Shuo and Fan, Zipei and Zhang, Jingbo},
  journal = {arXiv preprint arXiv:2611.35609},
  year    = {2026}
}
```

<div align="center">

# SeGo-WAM × LeRobot

**SeGo-WAM: Does Action Need Appearance? Semantics and Geometry Suffice**

Yu Liu<sup>1,2</sup>, Jialiang Zhang<sup>1</sup>, Haitao Lin<sup>2</sup>, Ziyi Cai<sup>3</sup>, Yanqi Bao<sup>4</sup>,<br>Zhitong Huang<sup>5</sup>, He Zhang<sup>2</sup>, Shuo Wang<sup>3</sup>, Zipei Fan<sup>1</sup>, Jingbo Zhang<sup>2</sup>

<sup>1</sup> Jilin University &nbsp; <sup>2</sup> Tencent Robotics X &nbsp; <sup>3</sup> Tsinghua University &nbsp; <sup>4</sup> Horizon Robotics &nbsp; <sup>5</sup> Tencent ARC Lab

[Paper](https://arxiv.org/abs/2611.35609) · [Project page](https://rainyrobo.github.io/SeGo-WAM/) · [Original implementation](https://github.com/RainyRobo/SeGo-WAM) · [LeRobot documentation](https://huggingface.co/docs/lerobot/main/third_party_policies) · [Checkpoints](#pretrained-checkpoints)

<img src="https://raw.githubusercontent.com/RainyRobo/SeGo-WAM/main/docs/assets/teaser.png" width="100%" alt="SeGo-WAM learns from RGB appearance and conditions actions on semantics and geometry.">

</div>

## News

- **[December 2026]** 🤗 Happy to bring SeGo-WAM to the [LeRobot](https://huggingface.co/docs/lerobot/main/third_party_policies) community! Our [policy plugin](https://github.com/RainyRobo/lerobot_policy_segowam) is now available for inference and fine-tuning.

## Overview

The SeGo-WAM team maintains this third-party policy plugin for Hugging Face LeRobot. Given three aligned RGB-D views, a 14-dimensional joint state and a language instruction, the policy predicts 32 steps of absolute joint positions.

- **World modeling.** RGB prediction supplies training supervision. The action expert conditions on current and predicted semantics and geometry.
- **LeRobot integration.** Standard LeRobot commands discover the installed policy as `segowam`.
- **Inference.** Load either pretrained RoboTwin checkpoint from the Hub for action chunks or inline action selection.
- **Fine-tuning.** Convert RoboTwin RGB-D demonstrations into LeRobot datasets and adapt the action expert with LoRA.

## Installation

Use Python 3.12 and a CUDA-enabled PyTorch installation for the full checkpoint. The plugin pins upstream LeRobot v0.7.0.

```bash
git clone https://github.com/RainyRobo/lerobot_policy_segowam.git
cd lerobot_policy_segowam
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

For dataset conversion and LoRA, install `uv pip install -e '.[data,training,peft]'`. For tests and packaging, use `uv pip install -e '.[test,dev]'`. See the [tested CUDA environment](docs/installation.md).

## Quick start

This synthetic frame exercises the full inference path. For robot observations, supply synchronized CPU tensors with the same keys and units. RGB is channel-first float in [0, 1], depth is in millimeters, and the state contains absolute joint positions.

```python
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot_policy_segowam import SeGoWAMConfig, SeGoWAMPolicy

repo = "RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random"
revision = "a162f63211879c389cc191a1297fb33be5fd068d"
config = SeGoWAMConfig.from_pretrained(repo, revision=revision)
config.device = "cuda:0"
policy = SeGoWAMPolicy.from_pretrained(repo, config=config, revision=revision, strict=True)
pre, post = make_pre_post_processors(SeGoWAMConfig(device="cpu"), pretrained_path=repo, revision=revision)

frame = {"task": "Click the bell.", "observation.state": torch.zeros(14)}
for camera in ("head_camera", "left_camera", "right_camera"):
    frame[f"observation.images.{camera}"] = torch.zeros(3, 240, 320)
    frame[f"observation.depth.{camera}"] = torch.full((1, 240, 320), 1000.0)

with torch.inference_mode():
    actions = post(policy.predict_action_chunk(pre(frame)).cpu())
assert actions.shape == (1, 32, 14) and torch.isfinite(actions).all()
```

Keep the observation on CPU for source-equivalent RGB resizing. The saved processors normalize state and restore actions to joint coordinates.

## Pretrained checkpoints

| Model | RoboTwin training data | Input | Horizon | Weights |
| --- | --- | --- | --- | --- |
| RoboTwin-Clean2Random | Clean demos | Three-view RGB-D, state, text | 32 | [Full base, 30.59 GB](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random) |
| RoboTwin-Full | Clean + randomized demos | Three-view RGB-D, state, text | 32 | [Full base, 30.59 GB](https://huggingface.co/RainyBot/SeGo-WAM-LeRobot-RoboTwin-Full) |

Both checkpoints include the frozen depth VAE and their own processors. To run RoboTwin-Full in the Quick Start, use repo ID `RainyBot/SeGo-WAM-LeRobot-RoboTwin-Full` and revision `4dfe5f208706c3a3fd5841127ef266541e59257a`. The one-step validation run produces a separate LoRA adapter.

## Dataset and fine-tuning

The converter expects 240 × 320 RGB and aligned uint16 millimeter depth. Supply the instruction and recording FPS explicitly. The example uses the public bell demonstration and the 30 FPS selected for validation.

```bash
base=RainyBot/SeGo-WAM-LeRobot-RoboTwin-Clean2Random
segowam-convert-dataset --episodes /path/to/episode403.hdf5 \
  --output /path/to/lerobot-rgbd --task 'Click the bell.' --fps 30
bash examples/finetune.sh "$base" /path/to/lerobot-rgbd /path/to/output
python examples/inference.py --checkpoint "$base" \
  --dataset-root /path/to/lerobot-rgbd --output /path/to/actions.pt
```

Targets are next-step absolute joint positions. Training uses checkpoint normalization and episode-aware padding. The one-step command tests integration on a single 48 GB GPU. See the [data conventions](docs/datasets.md) and [training notes](docs/training.md).

## Support and validation

| Feature | Status |
| --- | --- |
| LeRobot v0.7.0, automatic discovery, action chunks, inline inference | Supported |
| Strict Hub loading, full checkpoint save and reload, RGB-D conversion | Validated |
| Original-model action equivalence | Exact on the recorded fixed-input comparison |
| Single-GPU LoRA training, save, reload and inference | Smoke-tested |
| Full-parameter backward and optimizer update | Validated on small models |
| Full-scale full-parameter training, training from scratch, FSDP, RoboTwin benchmark reproduction | Not yet validated |
| Asynchronous inference and real-time chunking (RTC) | Outside supported scope |

## Documentation

| Guide | Contents |
| --- | --- |
| [Installation](docs/installation.md) | CUDA constraints and development setup |
| [Checkpoints](docs/checkpoints.md) · [Model card](docs/model_card.md) | Conversion, tensor checks and asset provenance |
| [Datasets](docs/datasets.md) · [Training](docs/training.md) | Demonstration download, sampling and LoRA |
| [Validation](docs/validation.md) · [Migration](docs/migration.md) | Executed checks, limitations and integration history |

## Acknowledgements

[Algorineko](https://github.com/Algorineko) initially developed the plugin in discussion with the [LeRobot maintainers](https://github.com/huggingface/lerobot/issues/5679). The SeGo-WAM team maintains it. Implementation and test preparation used AI assistance. The publishing authors are responsible for code review, executed results and asset licensing.

## License

The adapter uses [Apache-2.0](LICENSE). Vendored SeGo-WAM code uses MIT. Third-party components, model weights and datasets retain their respective terms. See the [third-party notices](THIRD_PARTY_NOTICES.md) and [model card](docs/model_card.md).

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

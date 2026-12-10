# Installation

Python 3.12 is required. The compatibility target is the unmodified official
LeRobot **v0.7.0** PyPI release. Runtime dependencies come from released Python
packages; no Git installation of LeRobot is needed.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[data,training,peft,test,dev]'
```

Run these commands from the cloned plugin repository. For inference alone, install the base package with `uv pip install -e .`. The dataset example also needs the `data` extra.

Choose a CUDA PyTorch build for GPU inference. CPU unit tests use small original
architecture instances; the released full checkpoint is a large GPU model.
No PyPI release is currently available. Distribution and import names deliberately
use `lerobot_policy_segowam`: LeRobot discovers installed distributions by this
prefix. Python callers import the plugin before parsing its config; the standard
LeRobot CLI discovers it automatically. No edited LeRobot fork is required.

For inference without a source checkout, install the plugin directly into your
Python 3.12 environment after selecting the appropriate PyTorch build:

```bash
uv pip install git+https://github.com/RainyRobo/lerobot_policy_segowam.git
```

For single-GPU training, select the physical GPU before Accelerate starts.
`SEGOWAM_GPU=1 bash examples/finetune.sh ...` exposes only GPU 1 and uses
logical `cuda:0`. This is an explicit launcher setting; model code reads no
environment variables. The script defaults to physical GPU 0.

The earlier development-commit implementation is retained at plugin commit
`9ee1e189670da34c1d6b5fb151ab71978fbdcdcb` and local branch
`baseline/dev-lerobot-3ac057e5`. To reproduce that historical baseline, use a
separate checkout/environment and its original installation instructions.
See [the stable-release compatibility report](compatibility-v0.7.0.md) for checks
and remaining limits. Do not mix the baseline checkout with this release environment.

For the exact CUDA dependency versions used for validation, install the official
PyTorch CUDA wheels first, then apply the recorded constraints:

```bash
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -c docs/requirements-v0.7.0-cu128.txt '.[data,training,peft,test,dev]'
```

The constraints describe the CUDA validation environment, including tooling;
use the CPU wheel index without these CUDA constraints for CPU-only CI.

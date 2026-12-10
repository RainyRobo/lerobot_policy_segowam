# Installation

Python 3.12 is required. The verified compatibility target is unmodified LeRobot
commit `3ac057e58c993a2def47275c3aed4ae58bf676d6` (0.7.1 development).
The broad packaging version range is not a claim that stable 0.7.0 provides every
processor hook used here; use the pinned commit until another version is tested.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install 'lerobot[dataset] @ git+https://github.com/huggingface/lerobot.git@3ac057e58c993a2def47275c3aed4ae58bf676d6'
uv pip install -e '.[training,test,dev]'
```

Choose a CUDA PyTorch build for GPU inference. CPU unit tests use small original
architecture instances; the released full checkpoint is a large GPU model.
No PyPI release is currently available. Distribution and import names deliberately
use `lerobot_policy_segowam`: LeRobot discovers installed distributions by this
prefix. Python callers import the plugin before parsing its config; the standard
LeRobot CLI discovers it automatically. No edited LeRobot fork is required.

For single-GPU training, select the physical GPU before Accelerate starts.
`SEGOWAM_GPU=1 bash examples/finetune.sh ...` exposes only GPU 1 and uses
logical `cuda:0`. This is an explicit launcher setting; model code reads no
environment variables. The script defaults to physical GPU 0.

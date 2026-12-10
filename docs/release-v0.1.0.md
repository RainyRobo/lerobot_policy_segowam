# v0.1.0 release preparation

Prepared locally; no GitHub Release, release tag, or PyPI publication is authorized
by this preparation task. Review [the compatibility report](compatibility-v0.7.0.md)
before publishing.

## Draft release notes

First standalone SeGo-WAM RGB-D policy plugin for unmodified LeRobot v0.7.0.
Includes standard policy/config discovery, checkpoint processors, explicit
checkpoint and RoboTwin HDF5 conversion tools, and a standard CLI LoRA example.
The full RoboTwin base checkpoint is distributed separately on Hugging Face.
The original four-stream computation is retained. This package does not bundle
model weights or require a modified LeRobot checkout.

See validation documentation for the tested scope. No benchmark success,
large-model full-parameter training, exact adapter-only router-counter resume,
FSDP, RTC, or asynchronous rollout support is claimed.

## Build and inspect

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install build twine
python -m build
python -m twine check dist/*
sha256sum dist/*
```

The outputs are `dist/lerobot_policy_segowam-0.1.0-py3-none-any.whl` and
`dist/lerobot_policy_segowam-0.1.0.tar.gz`. Both contain code and component notices;
neither contains checkpoint tensors. The wheel uses the `lerobot_policy_`
distribution prefix required for automatic discovery. Upload commands are omitted
because publication is a separate, explicit action.

Executed artifact sizes and SHA-256 hashes are recorded in
[the release artifact manifest](release-artifacts-v0.1.0.json).

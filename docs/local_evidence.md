# Local reproduction evidence

The paths below belong to the development host; they are not required by the
package and are not embedded in runtime model code.

- Assets and environments: `/data/zhangjialiang/segowam-lerobot/`.
- Pristine core checkout: `upstream-lerobot/`; `git status --porcelain` is empty.
- Native checkpoint: `plugin-checkpoint/RoboTwin/`.
- Standard full-model roundtrip: `plugin-roundtrip/RoboTwin/`.
- Converted real dataset: `real-dataset/`.
- Physical GPU 1 CLI result: `plugin-real-finetune-gpu1/checkpoints/000001/`.
- Tensor equality: `verification/plugin-tensors.json`.
- Full model equivalence: `verification/plugin-agreement.json`.
- Updated adapter matrices: `verification/plugin-real-training.json`.
- Fresh-process real observation: `verification/plugin-real-actions.json` and `.pt`.
- CPU tests: `/tmp/segowam-plugin-tests.log`.
- Pristine-core regression tests: `/tmp/segowam-plugin-core-regressions.log`.
- Wheel tests: `/tmp/segowam-plugin-wheel-tests.log`.
- Build and hooks: `/tmp/segowam-plugin-build.log`, `/tmp/segowam-plugin-precommit.log`.
- Full inference and training: `/tmp/segowam-plugin-agreement.log`,
  `/tmp/segowam-plugin-real-training-gpu1.log`, `/tmp/segowam-plugin-real-inference.log`.

The development interpreter uses an editable plugin and an unmodified upstream
checkout. A separate wheel interpreter uses installed wheels of both projects;
shared dependency files conserve disk and do not execute editable-install .pth
files from those other environments. Unit tests were copied outside the source
repository for that run. Check `lerobot.__file__` and
`lerobot_policy_segowam.__file__` to verify import locations.

A third environment, `plugin-clean-venv/`, resolves and installs dependencies
independently (CPU PyTorch 2.10.0), with no shared site-packages or .pth files.
Its 23 tests pass from `/tmp/segowam-plugin-wheel-check`; logs are
`/tmp/segowam-plugin-clean-install.log`, `/tmp/segowam-plugin-clean-deps.log`,
and `/tmp/segowam-plugin-clean-tests.log`. Fresh CI revealed a missing accelerate
test extra, now explicitly declared; user CLI training has an official training
extra. The annotation plugin in CI makes failures visible without log access.

The complete base release directory is
`/data/zhangjialiang/segowam-lerobot/publish/SeGo-WAM-LeRobot-RoboTwin`.
`verification/hub-publication.json` records the public upload and remote checksum
comparison; `verification/hub-strict-inference.json` records unauthenticated
strict Hub loading, restored processors and real-observation inference.
The fresh process uses the standard Hub cache in `hub-release-home/`; its large
weight is hardlinked after full local/remote SHA-256 matching. The write token
was supplied only to the uploader's memory, without auth login or token files.

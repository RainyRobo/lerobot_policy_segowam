# Training with LeRobot

The [fine-tuning launcher](../examples/finetune.sh) takes a base checkpoint, a
converted dataset root and an output directory. It runs one standard LeRobot
training step with rank-4 LoRA on the action attention query, key and value
projections. Set `SEGOWAM_GPU` to choose the physical GPU (default 0).

A train/save/reload/inference smoke test completed on one 48 GB GPU. The
resulting adapter references its base checkpoint. Use a local snapshot of the
validated Hub revision to pin the base. Adapter-only saves omit router-counter
buffers, so exact MoE warmup continuation remains unverified.

Full AdamW fine-tuning has a larger memory requirement. For 7.26B trainable
parameters, bf16 parameters, gradients and two bf16 optimizer moments alone
require about 54 GiB before frozen encoders and activations. CPU tests cover
all four losses and full-parameter backward on small instances. Full-scale
training and simulator benchmark reproduction remain unvalidated in this plugin.
For the paper's training recipe, see the [research implementation](https://github.com/RainyRobo/SeGo-WAM).

See [validation](validation.md) for executed runs and [compatibility](compatibility-v0.7.0.md)
for the stable-release environment and results.

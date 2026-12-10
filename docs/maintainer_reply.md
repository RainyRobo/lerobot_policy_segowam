# Historical draft reply for LeRobot #5679

Not posted automatically. This draft describes the preserved development baseline.
For current released-version evidence, see [v0.7.0 compatibility](compatibility-v0.7.0.md).

Thanks for the guidance, @Maximellerbach. The existing implementation has been
migrated to an independent `lerobot_policy_segowam` package, compatible with
unmodified LeRobot at commit 3ac057e5. Policy persistence uses the inherited
standard save/load path. Frozen components and the tokenizer are included in
the native checkpoint, with explicit local asset conversion and no model-side
environment lookups or auxiliary downloads.

The validation includes 107 plugin/core tests, exact preservation of all 2,449
original tensors, and zero action error against the research implementation and
a full standard save/reload. A real RGB-D RoboTwin episode has also completed a
one-step standard CLI LoRA fine-tune and fresh-process reload/inference. The repository documents the experiment's
limited scope and preserved component licenses. The publishing team has confirmed
redistribution authorization, and the complete base checkpoint is public at
https://huggingface.co/Algorineko/SeGo-WAM-LeRobot-RoboTwin. Unauthenticated
strict Hub loading and real-observation inference have passed. No benchmark
success or full-model training reproduction is claimed.

Repository: https://github.com/Algorineko/lerobot_policy_segowam

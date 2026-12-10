#!/usr/bin/env bash
set -euo pipefail
# Explicit base checkpoint, local RGB-D LeRobotDataset and output directory.
CUDA_VISIBLE_DEVICES="${SEGOWAM_GPU:-0}" lerobot-train \
  --policy.path="$1" \
  --dataset.repo_id=local/segowam-rgbd --dataset.root="$2" \
  --policy.device=cuda:0 --policy.push_to_hub=false \
  --peft.target_modules='model.action_expert.blocks.*.self_attn.[qkv]' \
  --peft.r=4 --peft.lora_alpha=4 \
  --batch_size=1 --num_workers=0 --steps=1 --log_freq=1 \
  --save_freq=1 --env_eval_freq=0 --trackio.enable=false \
  --output_dir="$3" --job_name=segowam-real-rgbd-smoke

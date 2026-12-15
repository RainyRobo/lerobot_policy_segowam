#!/usr/bin/env bash
# LoRA fine-tuning of the action expert with standard lerobot-train.
#
# Usage: finetune.sh BASE_CHECKPOINT DATASET_ROOT OUTPUT_DIR [lerobot-train options]
# Extra options override the defaults below, e.g. --steps=20000 --save_freq=5000.
# The defaults run a single step to check the setup. SEGOWAM_GPU selects the GPU.
set -euo pipefail
CUDA_VISIBLE_DEVICES="${SEGOWAM_GPU:-0}" lerobot-train \
  --policy.path="$1" \
  --dataset.repo_id=local/segowam-rgbd --dataset.root="$2" \
  --policy.device=cuda:0 --policy.push_to_hub=false \
  --peft.target_modules='model.action_expert.blocks.*.self_attn.[qkv]' \
  --peft.r=4 --peft.lora_alpha=4 \
  --batch_size=1 --num_workers=0 --steps=1 --log_freq=1 \
  --save_freq=1 --env_eval_freq=0 --trackio.enable=false \
  --output_dir="$3" --job_name=segowam-lora \
  "${@:4}"

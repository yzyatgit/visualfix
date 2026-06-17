#!/usr/bin/env bash
# 一键汇总 lora_b2_no_type 的 eval 分项表
# 用法:  bash scripts/b2_eval_no_type.sh
#       bash scripts/b2_eval_no_type.sh --markdown
set -euo pipefail

export B2_TRAIN_LOG="${B2_TRAIN_LOG:-/root/autodl-tmp/yzy/outputs/lora_b2_no_type/train.log}"
export B2_WANDB_OUTPUT="${B2_WANDB_OUTPUT:-/root/yzy/lora_b2_no_type/wandb/run-*/files/output.log}"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$REPO/scripts/b2_eval.sh" "$@"

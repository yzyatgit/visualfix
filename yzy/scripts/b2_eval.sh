#!/usr/bin/env bash
# 一键汇总 B2 eval 分项表（默认从 bjb1 训练机拉日志）
# 用法:  bash /root/yzy/scripts/b2_eval.sh
#       bash /root/yzy/scripts/b2_eval.sh --markdown
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${B2_SSH:-root@connect.bjb1.seetacloud.com}"
PORT="${B2_SSH_PORT:-31920}"
TRAIN_LOG="${B2_TRAIN_LOG:-/root/autodl-tmp/yzy/outputs/lora_b2/train.log}"
WANDB_OUT="${B2_WANDB_OUTPUT:-/root/yzy/lora_b2/wandb/run-*/files/output.log}"

SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=no "$HOST")

TMP_LOG="$(mktemp)"
TMP_LOSS="$(mktemp)"
trap 'rm -f "$TMP_LOG" "$TMP_LOSS"' EXIT

"${SSH[@]}" cat "$TRAIN_LOG" >"$TMP_LOG"
if "${SSH[@]}" cat $WANDB_OUT >"$TMP_LOSS" 2>/dev/null && [[ -s "$TMP_LOSS" ]]; then
  python3 "$REPO/scripts/b2_eval_table.py" --log "$TMP_LOG" --loss-log "$TMP_LOSS" "$@"
else
  python3 "$REPO/scripts/b2_eval_table.py" --log "$TMP_LOG" "$@"
fi

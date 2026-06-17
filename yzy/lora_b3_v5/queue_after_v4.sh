#!/usr/bin/env bash
# 5090 单卡：等 b3_v4 完全结束后再启动 v5
set -euo pipefail

is_v4_running() {
  pgrep -f "/root/yzy/lora_b3_v4.*train.py" >/dev/null 2>&1 \
    || pgrep -f "outputs/lora_b3_v4" >/dev/null 2>&1
}

echo "[b3_v5_queue] waiting for b3_v4 to finish..."
while is_v4_running; do
  echo "[b3_v5_queue] b3_v4 still active ($(date))"
  sleep 60
done
# 额外等待 GPU 释放
sleep 90
if is_v4_running; then
  echo "[b3_v5_queue] b3_v4 resumed, abort start"
  exit 1
fi

echo "[b3_v5_queue] starting B3-v5 at $(date)"
cd "$(dirname "$0")"
mkdir -p /root/autodl-tmp/yzy/outputs/lora_b3_v5
bash run.sh 2>&1 | tee /root/autodl-tmp/yzy/outputs/lora_b3_v5/train.log

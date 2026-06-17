#!/usr/bin/env bash
# v4 ∥ v5 并行；等 v5 真正起来后，任一 B3 结束即启动 B2-v3
set -euo pipefail

is_v4_running() {
  pgrep -f "/root/yzy/lora_b3_v4.*train.py" >/dev/null 2>&1 \
    || pgrep -f "lora_b3_v4" >/dev/null 2>&1
}

is_v5_running() {
  pgrep -f "/root/yzy/lora_b3_v5.*train.py" >/dev/null 2>&1 \
    || pgrep -f "lora_b3_v5" >/dev/null 2>&1
}

echo "[b2_v3_queue] phase1: ensure B3-v5 is up (if v4 still running)..."
for _ in $(seq 1 30); do
  if is_v5_running; then
    echo "[b2_v3_queue] B3-v5 detected"
    break
  fi
  if ! is_v4_running; then
    echo "[b2_v3_queue] v4 already done before v5 detected"
    break
  fi
  echo "[b2_v3_queue] waiting for v5 process ($(date))"
  sleep 20
done

echo "[b2_v3_queue] phase2: wait until at least one of v4/v5 finishes..."
while is_v4_running && is_v5_running; do
  echo "[b2_v3_queue] both active: v4=$(is_v4_running && echo yes || echo no) v5=$(is_v5_running && echo yes || echo no) ($(date))"
  sleep 60
done

echo "[b2_v3_queue] one B3 ended; settle 90s"
sleep 90

echo "[b2_v3_queue] starting B2-v3 at $(date)"
cd "$(dirname "$0")"
mkdir -p /root/autodl-tmp/yzy/outputs/lora_b2_no_type_v3
bash run.sh 2>&1 | tee /root/autodl-tmp/yzy/outputs/lora_b2_no_type_v3/train.log

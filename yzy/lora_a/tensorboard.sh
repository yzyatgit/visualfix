#!/usr/bin/env bash
# 训练曲线（train/loss、eval/loss 等）：默认读 config 展开后的日志目录
# 浏览器打开控制台打印的 URL；平台若映射 6006，可改为 --port 6006 --bind_all
set -euo pipefail
LOGDIR="${YZY_TENSORBOARD_LOGDIR:-/root/autodl-tmp/yzy/outputs/lora_a/tensorboard}"
PORT="${YZY_TENSORBOARD_PORT:-6006}"
exec tensorboard --logdir "$LOGDIR" --port "$PORT" --bind_all

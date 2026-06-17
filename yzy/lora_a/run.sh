#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# 减轻显存碎片（可选）
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate yzy_lora 2>/dev/null || true
fi
exec python train.py "$@"

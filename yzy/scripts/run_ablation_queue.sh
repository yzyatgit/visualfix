#!/usr/bin/env bash
# 已迁移至 ablation_runner；本脚本保留为兼容入口。
set -euo pipefail
cd /root/yzy
if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate yzy_lora 2>/dev/null || true
fi
exec python scripts/ablation_runner.py --track A --resume "$@"

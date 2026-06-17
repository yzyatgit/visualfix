#!/usr/bin/env bash
# 跳过 Pipeline 相关任务，只跑 A4/A6 + Track B（B1/B2/FR_L1/B5）。
set -euo pipefail

LOG_DIR="/root/autodl-tmp/yzy/outputs/ablation_study"
REPO="/root/yzy"
log() { echo "[no_pipeline] $*"; }

# shellcheck disable=SC1091
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd "${REPO}"

run_track() {
  local track="$1"
  local logfile="${LOG_DIR}/runner_track_${track}_nopipe.log"
  log "start Track ${track} -> ${logfile}"
  python scripts/ablation_runner.py --resume --track "${track}" 2>&1 | tee "${logfile}"
}

run_track A
run_track B
log "done at $(date -Iseconds)"

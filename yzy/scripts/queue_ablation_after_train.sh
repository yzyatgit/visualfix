#!/usr/bin/env bash
# 等 B2/B3 训练结束且 Track A runner 退出后，自动续跑 Track B → mark slots → Track C。
set -euo pipefail

LOG_DIR="/root/autodl-tmp/yzy/outputs/ablation_study"
REPO="/root/yzy"

log() { echo "[ablation_queue] $*"; }

train_running() {
  local pid cwd
  for pid in $(pgrep -f "python.*train\.py" 2>/dev/null || true); do
    cwd="$(readlink -f "/proc/${pid}/cwd" 2>/dev/null || true)"
    case "${cwd}" in
      */lora_b2_no_type_v3 | */lora_b3_v4 | */lora_b3_v5) return 0 ;;
    esac
  done
  return 1
}

wait_training() {
  log "phase1: wait for B2-v3 / B3-v4/v5 training to finish..."
  while train_running; do
    log "training active ($(date -Iseconds))"
    sleep 120
  done
  log "training finished; settle 90s for GPU memory"
  sleep 90
}

wait_track_a_runner() {
  log "phase2: wait for Track A ablation_resume session..."
  while tmux has-session -t ablation_resume 2>/dev/null; do
    log "ablation_resume still running ($(date -Iseconds))"
    sleep 60
  done
  log "Track A runner exited"
}

run_runner() {
  local track="$1"
  local extra="${2:-}"
  local logfile="${LOG_DIR}/runner_track_${track,,}_auto.log"
  log "phase: start Track ${track} -> ${logfile}"
  cd "${REPO}"
  # shellcheck disable=SC1091
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate yzy_lora
  # shellcheck disable=SC2086
  python scripts/ablation_runner.py --resume ${extra} --track "${track}" 2>&1 | tee "${logfile}"
}

mkdir -p "${LOG_DIR}"
wait_training
wait_track_a_runner

run_runner B
run_runner C "--mark-slots-final"

log "all queued tracks finished at $(date -Iseconds)"

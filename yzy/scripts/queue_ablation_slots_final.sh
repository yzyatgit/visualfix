#!/usr/bin/env bash
# 冻结 slot_2/3 为生产最优，补跑需最优权重、但不依赖完整 Pipeline 的实验。
set -euo pipefail

LOG_DIR="/root/autodl-tmp/yzy/outputs/ablation_study"
REPO="/root/yzy"
log() { echo "[slots_final] $*"; }

source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd "${REPO}"

log "mark slots_final (slot_2=no_type@1500, slot_3=v3@200)"
python scripts/ablation_runner.py --resume --mark-slots-final

ONLY="B1b_b2_validation,B2b_b3_validation,B3_prompt_with_type,B4_vision_batch,FR_L1_joint_strict,B5_rq3_summary"
LOG="${LOG_DIR}/runner_slots_final.log"
log "run --only ${ONLY}"
python scripts/ablation_runner.py --resume --only "${ONLY}" 2>&1 | tee "${LOG}"

python scripts/build_ablation_figures.py --out-root "${LOG_DIR}" 2>/dev/null || true
log "done at $(date -Iseconds)"

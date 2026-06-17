#!/usr/bin/env bash
# Wait for A1 + A2 API evals to finish, then run C3 (resume checkpoint).
set -euo pipefail

CASES="${CASES:-/root/yx/cases/pipeline_eval_a_test.jsonl}"
N="${N:-200}"
OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/yzy/outputs/ablation_study}"
YX_ABLATION="${YX_ABLATION_ROOT:-/root/yx_ablation}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/yzy_lora/bin/python}"
C3_OUT="${C3_OUT_DIR:-${OUT_ROOT}/a_test_c3_pipeline_vs_a_followup_20260615_013834}"
A1_OUT_DIR="${A1_OUT_DIR:-}"
A2_OUT_DIR="${A2_OUT_DIR:-}"
POLL_SEC="${POLL_SEC:-120}"

if [[ -z "$A1_OUT_DIR" || -z "$A2_OUT_DIR" ]]; then
  echo "A1_OUT_DIR and A2_OUT_DIR required" >&2
  exit 1
fi

RUN_ID="after_api_$(date +%Y%m%d_%H%M%S)"
LOG="${OUT_ROOT}/queue_wait_api_then_c3_${RUN_ID}.log"
exec > >(tee -a "$LOG") 2>&1

source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora

echo "[wait-c3] started $(date -Is)"
echo "[wait-c3] A1=$A1_OUT_DIR"
echo "[wait-c3] A2=$A2_OUT_DIR"
echo "[wait-c3] C3=$C3_OUT"

api_done_runs() {
  local dir="$1"
  python3 - <<PY
import json
from pathlib import Path
p = Path("$dir")
ck = p / "checkpoint.json"
if ck.exists():
    print(len(json.loads(ck.read_text()).get("completed_keys") or []))
else:
    rec = p / "records.jsonl"
    print(sum(1 for l in rec.read_text().splitlines() if l.strip()) if rec.exists() else 0)
PY
}

wait_api_done() {
  local label="$1"
  local dir="$2"
  while true; do
    local running=""
    running="$(pgrep -af "batch_api_eval.py" 2>/dev/null | grep -F "$dir" | grep -v pgrep || true)"
    local n
    n="$(api_done_runs "$dir")"
    echo "[wait-c3] $label running=${running:+yes} done=${n}/${N}"
    if [[ -z "$running" && "$n" -ge "$N" ]]; then
      echo "[wait-c3] $label complete (${n}/${N} checkpointed)"
      return 0
    fi
    sleep "$POLL_SEC"
  done
}

wait_api_done "A1" "$A1_OUT_DIR"
wait_api_done "A2" "$A2_OUT_DIR"

echo "=== C3 @ $(date -Is) ==="
cd "$YX_ABLATION"
set +e
"$PYTHON_BIN" scripts/batch_pipeline_eval.py \
  --n "$N" --k 5 --compare-scheme-a \
  --cases "$CASES" \
  --out-dir "$C3_OUT"
c3_rc=$?
set -e
if [[ "$c3_rc" -ne 0 ]]; then
  echo "[wait-c3] C3 incomplete (exit=$c3_rc), re-run same command to resume"
  exit "$c3_rc"
fi
echo "[wait-c3] C3 done $(date -Is)"

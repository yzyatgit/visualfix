#!/usr/bin/env bash
# Wait for the a_test C2 batch to finish, then run C3 + API follow-ups on the same case set.
set -euo pipefail

C2_OUT_DIR="${C2_OUT_DIR:-/root/autodl-tmp/yzy/outputs/ablation_study/a_test_block20_20260613_220035}"
CASES="${CASES:-/root/yx/cases/pipeline_eval_a_test.jsonl}"
N="${N:-200}"
OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/yzy/outputs/ablation_study}"
YX_ABLATION="${YX_ABLATION_ROOT:-/root/yx_ablation}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/yzy_lora/bin/python}"
POLL_SEC="${POLL_SEC:-120}"

RUN_ID="followup_$(date +%Y%m%d_%H%M%S)"
LOG="${OUT_ROOT}/queue_after_c2_${RUN_ID}.log"

exec > >(tee -a "$LOG") 2>&1

source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora

echo "[queue] started at $(date -Is)"
echo "[queue] waiting for C2: $C2_OUT_DIR"
echo "[queue] cases: $CASES (n=$N)"
echo "[queue] log: $LOG"

wait_for_c2() {
  while true; do
    local running=""
    running="$(pgrep -af "batch_pipeline_eval.py" 2>/dev/null | grep -F "$C2_OUT_DIR" | grep -v "pgrep" || true)"
    local count=0
    if [[ -f "$C2_OUT_DIR/records.jsonl" ]]; then
      count="$(python3 - <<PY
from pathlib import Path
print(sum(1 for l in Path("$C2_OUT_DIR/records.jsonl").read_text().splitlines() if l.strip()))
PY
)"
    fi
    local done_marker=0
    [[ -f "$C2_OUT_DIR/fix_rate_vs_k.json" || -f "$C2_OUT_DIR/timing_summary.json" ]] && done_marker=1

    echo "[wait] $(date -Is) running=${running:+yes} records=${count}/600 done_marker=${done_marker}"
    if [[ -z "$running" && ( "$count" -ge 600 || "$done_marker" -eq 1 ) ]]; then
      echo "[wait] C2 complete"
      return 0
    fi
    sleep "$POLL_SEC"
  done
}

run_step() {
  local name="$1"
  shift
  echo ""
  echo "=== ${name} @ $(date -Is) ==="
  echo "[cmd] $*"
  "$@"
  echo "=== ${name} done @ $(date -Is) ==="
}

wait_for_c2

C3_OUT="${C3_OUT_DIR:-${OUT_ROOT}/a_test_c3_pipeline_vs_a_${RUN_ID}}"
A1_OUT_DIR="${OUT_ROOT}/a_test_a1_api_end2end_${RUN_ID}"
A2_OUT_DIR="${OUT_ROOT}/a_test_a2_api_pipeline_${RUN_ID}"

# A1 -> A2 -> C3 (API 实验优先；C3 可用 C3_OUT_DIR 续跑已有 checkpoint)
if [[ -z "${SKIP_API:-}" ]]; then
  run_step "A1 API end_to_end" \
    bash -lc "cd /root/yzy && '$PYTHON_BIN' scripts/batch_api_eval.py \
      --n '$N' --strategy end_to_end --provider api \
      --cases '$CASES' \
      --out-dir '$A1_OUT_DIR'"

  run_step "A2 API pipeline" \
    bash -lc "cd /root/yzy && '$PYTHON_BIN' scripts/batch_api_eval.py \
      --n '$N' --strategy pipeline --provider api \
      --cases '$CASES' \
      --out-dir '$A2_OUT_DIR'"
else
  echo "[queue] SKIP_API set — skipping A1/A2"
fi

run_step "C3 pipeline vs scheme A" \
  bash -lc "cd '$YX_ABLATION' && '$PYTHON_BIN' scripts/batch_pipeline_eval.py \
    --n '$N' --k 5 --compare-scheme-a \
    --cases '$CASES' \
    --out-dir '$C3_OUT'"

SUMMARY="${OUT_ROOT}/queue_after_c2_${RUN_ID}_summary.json"
python3 - <<PY
import json
from pathlib import Path

def read_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None

out = {
    "run_id": "$RUN_ID",
    "c2_out": "$C2_OUT_DIR",
    "cases": "$CASES",
    "n": int("$N"),
    "c3_out": "$C3_OUT",
    "a1_out_dir": "$A1_OUT_DIR",
    "a2_out_dir": "$A2_OUT_DIR",
}
c3 = Path("$C3_OUT")
if (c3 / "rq2_pipeline_vs_scheme_a.json").exists():
    out["rq2"] = read_json(c3 / "rq2_pipeline_vs_scheme_a.json")
elif (c3 / "fix_rate_vs_k.json").exists():
    data = read_json(c3 / "fix_rate_vs_k.json")
    out["rq2"] = data.get("rq2_pipeline_vs_scheme_a") if data else None
for key, path in [("a1", "$A1_OUT_DIR/results.json"), ("a2", "$A2_OUT_DIR/results.json")]:
    data = read_json(path)
    if data:
        out[key] = {k: data[k] for k in ("strategy", "provider", "n", "fix_rate", "status") if k in data}
Path("$SUMMARY").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
PY

echo "[queue] all follow-up steps finished @ $(date -Is)"
echo "[queue] summary: $SUMMARY"

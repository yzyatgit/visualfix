#!/usr/bin/env bash
# Resume incomplete A2 then C3 on the same out dirs (after bugfixes).
set -euo pipefail

CASES="${CASES:-/root/yx/cases/pipeline_eval_a_test.jsonl}"
N="${N:-200}"
OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/yzy/outputs/ablation_study}"
YX_ABLATION="${YX_ABLATION_ROOT:-/root/yx_ablation}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/yzy_lora/bin/python}"
A2_OUT="${A2_OUT_DIR:-${OUT_ROOT}/a_test_a2_api_pipeline_followup_20260615_091317}"
C3_OUT="${C3_OUT_DIR:-${OUT_ROOT}/a_test_c3_pipeline_vs_a_followup_20260615_013834}"

RUN_ID="resume_$(date +%Y%m%d_%H%M%S)"
LOG="${OUT_ROOT}/queue_resume_a2_c3_${RUN_ID}.log"
exec > >(tee -a "$LOG") 2>&1

source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora

echo "[resume] started $(date -Is)"
echo "[resume] A2=$A2_OUT"
echo "[resume] C3=$C3_OUT"

# Drop stale "complete" markers from partial runs.
for dir in "$A2_OUT" "$C3_OUT"; do
  if [[ -f "$dir/checkpoint.json" ]]; then
    python3 - <<PY
import json
from pathlib import Path
p = Path("$dir")
ck = json.loads((p / "checkpoint.json").read_text())
done = len(ck.get("completed_keys") or [])
total = int(ck.get("total_runs") or 0)
if done < total:
    for name in ("results.json",):
        f = p / name
        if f.exists():
            f.unlink()
            print(f"[resume] removed stale {f}")
    prog = p / "progress.json"
    if prog.exists():
        pr = json.loads(prog.read_text())
        pr["status"] = "in_progress"
        prog.write_text(json.dumps(pr, ensure_ascii=False, indent=2) + "\n")
        print(f"[resume] reset progress status in {prog}")
PY
  fi
done

echo "=== A2 resume @ $(date -Is) ==="
cd /root/yzy
set +e
"$PYTHON_BIN" scripts/batch_api_eval.py \
  --n "$N" --strategy pipeline --provider api \
  --cases "$CASES" --out-dir "$A2_OUT" --resume
a2_rc=$?
set -e
if [[ "$a2_rc" -ne 0 ]]; then
  echo "[resume] A2 incomplete exit=$a2_rc — fix and re-run this script"
  exit "$a2_rc"
fi
echo "[resume] A2 done $(date -Is)"

echo "=== C3 resume @ $(date -Is) ==="
cd "$YX_ABLATION"
set +e
"$PYTHON_BIN" scripts/batch_pipeline_eval.py \
  --n "$N" --k 5 --compare-scheme-a \
  --cases "$CASES" \
  --out-dir "$C3_OUT" --resume
c3_rc=$?
set -e
if [[ "$c3_rc" -ne 0 ]]; then
  echo "[resume] C3 incomplete exit=$c3_rc — re-run to continue"
  exit "$c3_rc"
fi
echo "[resume] all done $(date -Is)"

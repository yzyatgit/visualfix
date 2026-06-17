#!/usr/bin/env bash
# D3：qwen3.6-plus vs QLoRA（yzy L1）
# 先 n=50 冒烟，成功则 --append 续跑 offset=50 的 150 条（不重跑前 50）
set -euo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd /root/yzy

OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/yzy/outputs/ablation_study}"
API_MODEL="${API_MODEL:-qwen3.6-plus}"
API_ENV_FILE="${API_ENV_FILE:-/root/yx/backend/.env}"
SMOKE_N="${SMOKE_N:-50}"
CONTINUE_N="${CONTINUE_N:-150}"
CONTINUE_OFFSET="${CONTINUE_OFFSET:-50}"
LOG="${OUT_ROOT}/api_36_plus_run.log"

B2_OUT="$OUT_ROOT/tasks/D3_api_36_b2"
B3_OUT="$OUT_ROOT/tasks/D3_api_36_b3"

_run_b2() {
  local extra=("$@")
  python scripts/analyze_b2_no_type_errors.py \
    --provider api --api-model "$API_MODEL" --api-env-file "$API_ENV_FILE" \
    --glob '/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet' \
    --no-export-error-images \
    --out-dir "$B2_OUT" "${extra[@]}"
}

_run_b3() {
  local extra=("$@")
  python scripts/analyze_b3_errors.py \
    --provider api --api-model "$API_MODEL" --api-env-file "$API_ENV_FILE" \
    --glob '/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet' \
    --out-dir "$B3_OUT" "${extra[@]}"
}

{
  echo "[D3] smoke n=$SMOKE_N model=$API_MODEL"
  _run_b2 --max-samples "$SMOKE_N" --offset 0
  _run_b3 --max-samples "$SMOKE_N" --offset 0

  b2_n=$(wc -l < "$B2_OUT/records.jsonl")
  b3_n=$(wc -l < "$B3_OUT/records.jsonl")
  echo "[D3] smoke done B2=$b2_n B3=$b3_n"
  if [[ "$b2_n" -lt "$SMOKE_N" || "$b3_n" -lt "$SMOKE_N" ]]; then
    echo "[D3] smoke incomplete, skip continue" >&2
    exit 1
  fi

  echo "[D3] continue n=$CONTINUE_N offset=$CONTINUE_OFFSET (--append)"
  _run_b2 --max-samples "$CONTINUE_N" --offset "$CONTINUE_OFFSET" --append
  _run_b3 --max-samples "$CONTINUE_N" --offset "$CONTINUE_OFFSET" --append

  echo "[D3] final B2=$(wc -l < "$B2_OUT/records.jsonl") B3=$(wc -l < "$B3_OUT/records.jsonl")"
  python scripts/ablation_rq3_summary.py --out-root "$OUT_ROOT"
  echo "D3_DONE"
} 2>&1 | tee -a "$LOG"

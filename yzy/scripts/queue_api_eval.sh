#!/usr/bin/env bash
# Track A（yx）：Qwen API 评测 — 依赖 yx/backend Pipeline，当前未跑通，禁止执行。
# 待 yx 系统端到端验证通过后再取消本注释并运行。
echo "[queue_api_eval] BLOCKED: yx pipeline not validated. Exit." >&2
exit 1
set -euo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd /root/yzy

OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/yzy/outputs/ablation_study}"
N="${N:-20}"
CASES="${CASES:-/root/yx/cases/pipeline_eval.jsonl}"

echo "[api_eval] n=$N cases=$CASES out=$OUT_ROOT"

python scripts/batch_api_eval.py \
  --n "$N" --strategy end_to_end --provider api \
  --cases "$CASES" \
  --out "$OUT_ROOT/rq1_qwen_api_end2end.json"

python scripts/batch_api_eval.py \
  --n "$N" --strategy pipeline --provider api \
  --cases "$CASES" \
  --out "$OUT_ROOT/rq1_qwen_api_pipeline.json"

python scripts/ablation_rq1_final.py --out-root "$OUT_ROOT"

echo "[api_eval] done"

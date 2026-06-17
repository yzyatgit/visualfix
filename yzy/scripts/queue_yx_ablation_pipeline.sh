#!/usr/bin/env bash
# L2 Pipeline 消融队列（在 5090 上跑；使用 /root/yx_ablation 副本，不修改 /root/yx）
set -euo pipefail

YX_ABLATION_ROOT="${YX_ABLATION_ROOT:-/root/yx_ablation}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/yzy_lora/bin/python}"
CASES="${CASES:-/root/yx/cases/pipeline_eval.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/yzy/outputs/ablation_study}"
N="${N:-200}"
K="${K:-1,5,10}"
RUN_ID="${RUN_ID:-ablation_$(date +%Y%m%d)}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora

cd "$YX_ABLATION_ROOT"

echo "[queue] yx_ablation root: $YX_ABLATION_ROOT"
echo "[queue] cases: $CASES (n=$N)"
echo "[queue] out: $OUT_DIR run_id=$RUN_ID"

# 1) Mock 冒烟（无需 GPU 推理）
echo "=== smoke: mock n=3 k=1 ==="
"$PYTHON_BIN" scripts/batch_pipeline_eval.py \
  --mock --n 3 --k 1 \
  --cases "$CASES" \
  --out-dir "$OUT_DIR/smoke_${RUN_ID}"

# 2) Finetuned 小样本冒烟
echo "=== smoke: finetuned n=3 k=1 ==="
"$PYTHON_BIN" scripts/batch_pipeline_eval.py \
  --n 3 --k 1 \
  --cases "$CASES" \
  --out-dir "$OUT_DIR/smoke_finetuned_${RUN_ID}"

# 3) C2 Fix Rate@K
echo "=== C2: fix rate @K n=$N k=$K ==="
"$PYTHON_BIN" scripts/batch_pipeline_eval.py \
  --n "$N" --k "$K" \
  --cases "$CASES" \
  --out-dir "$OUT_DIR"

# 4) C3 Pipeline vs Scheme A
echo "=== C3: pipeline vs scheme A ==="
"$PYTHON_BIN" scripts/batch_pipeline_eval.py \
  --n "$N" --k 5 \
  --compare-scheme-a \
  --cases "$CASES" \
  --out-dir "$OUT_DIR"

echo "[queue] done. outputs under $OUT_DIR"

#!/usr/bin/env bash
# D1/D2：方案 B 模块 vs DashScope 大模型 API（纯 yzy L1，不跑 yx Pipeline）
set -euo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd /root/yzy

OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/yzy/outputs/ablation_study}"
N="${N:-200}"
API_MODEL="${API_MODEL:-qwen-vl-max}"
API_ENV_FILE="${API_ENV_FILE:-/root/yx/backend/.env}"

echo "[D1/D2] n=$N model=$API_MODEL env_file=$API_ENV_FILE"

python scripts/analyze_b2_no_type_errors.py \
  --provider api --api-model "$API_MODEL" --api-env-file "$API_ENV_FILE" \
  --glob '/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet' \
  --max-samples "$N" --offset 0 --no-export-error-images \
  --out-dir "$OUT_ROOT/tasks/D1_api_vlm_b2"

python scripts/analyze_b3_errors.py \
  --provider api --api-model "$API_MODEL" --api-env-file "$API_ENV_FILE" \
  --glob '/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet' \
  --max-samples "$N" --offset 0 \
  --out-dir "$OUT_ROOT/tasks/D2_api_vlm_b3"

python scripts/ablation_rq3_summary.py --out-root "$OUT_ROOT"
echo "[D1/D2] done"

#!/usr/bin/env bash
# yzy-only 待完成消融：在 5090（有 GPU + parquet）上一次性执行。
# 用法: bash scripts/queue_yzy_pending_ablations.sh
set -euo pipefail

source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd /root/yzy

OUT_ROOT="${OUT_ROOT:-/root/autodl-tmp/yzy/outputs/ablation_study}"
SLOT2="${SLOT2:-/root/autodl-tmp/yzy/finetuned_models/slot_2/lora_adapter}"
SLOT3="${SLOT3:-/root/autodl-tmp/yzy/finetuned_models/slot_3/lora_adapter}"
BASE_TEXT="${BASE_TEXT:-/root/autodl-tmp/yzy/ori_model_text}"
B3_VAL="${B3_VAL:-/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet}"
B2_VAL="${B2_VAL:-/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet}"

mkdir -p "${OUT_ROOT}/tasks"
LOG="${OUT_ROOT}/queue_yzy_pending.log"
exec > >(tee -a "${LOG}") 2>&1

echo "=== queue_yzy_pending_ablations $(date -Iseconds) ==="
echo "OUT_ROOT=${OUT_ROOT}"

echo "[0] B2/B3 pairing coverage (case_id key)"
python scripts/inspect_b2_b3_pairing.py \
  --glob-b2 "${B2_VAL}" --glob-b3 "${B3_VAL}" --max-b2 5000 \
  --out "${OUT_ROOT}/b2_b3_pairing_report.json"

echo "[1] A5 text zeroshot n=200"
python scripts/b3_text_baseline_eval.py \
  --base-model "${BASE_TEXT}" --glob "${B3_VAL}" --max-samples 200 \
  --out-dir "${OUT_ROOT}/tasks/A5_b3_text_zeroshot_200"

echo "[2] B3_prompt_with_type n=200 (defect_type 已修复传入 prompt)"
python scripts/analyze_b3_errors.py \
  --adapter "${SLOT3}" --prompt-mode with_type \
  --glob "${B3_VAL}" --max-samples 200 --offset 0 \
  --out-dir "${OUT_ROOT}/tasks/B3_prompt_with_type_200"

echo "[3] B3_A3 with_candidates prompt n=200"
python scripts/analyze_b3_errors.py \
  --adapter "${SLOT3}" --prompt-mode with_candidates \
  --glob "${B3_VAL}" --max-samples 200 --offset 0 \
  --out-dir "${OUT_ROOT}/tasks/B3_A3_prompt_candidates"

echo "[4] B3_A4 no-constrain-property n=200"
python scripts/analyze_b3_errors.py \
  --adapter "${SLOT3}" --no-constrain-property \
  --glob "${B3_VAL}" --max-samples 200 --offset 0 \
  --out-dir "${OUT_ROOT}/tasks/B3_A4_no_constrain_property"

echo "[5] B4b B3 images_only vision batch"
python scripts/vision_ablation_batch.py \
  --module b3 --b3-prompt-mode images_only \
  --adapter-b3 "${SLOT3}" --glob-b3 "${B3_VAL}" \
  --out "${OUT_ROOT}/vision_ablation_b3_images_only_summary.json"

echo "[6] FR-L1 case_id hard pairing n=200"
python scripts/pipeline_joint_strict.py \
  --b2-adapter "${SLOT2}" --b3-adapter "${SLOT3}" \
  --glob-b2 "${B2_VAL}" --glob-b3 "${B3_VAL}" \
  --pair-mode case_id --max-samples 200 --offset 0 \
  --p-b2 0.45 --p-b3 0.57 \
  --out "${OUT_ROOT}/joint_strict_case_id.json"

echo "[7] RQ3 summary + figures + bundle"
python scripts/ablation_rq3_summary.py --out-root "${OUT_ROOT}"
python scripts/build_ablation_figures.py --out-root "${OUT_ROOT}"
bash scripts/ablation_bundle.sh "${OUT_ROOT}"

echo "=== done $(date -Iseconds) ==="

#!/usr/bin/env bash
# 打包 ablation_study 目录：tar.gz + SHA256SUMS + MASTER_ABLATION
set -euo pipefail

OUT_ROOT="${1:-/root/autodl-tmp/yzy/outputs/ablation_study}"
STAMP="$(date +%Y%m%d)"
BUNDLE_NAME="ablation_study_${STAMP}"
BUNDLE_DIR="${OUT_ROOT}/${BUNDLE_NAME}"
ARCHIVE="${OUT_ROOT}/${BUNDLE_NAME}.tar.gz"

mkdir -p "${BUNDLE_DIR}/reports" "${BUNDLE_DIR}/figures"

cp -f "${OUT_ROOT}/run_checkpoint.json" "${BUNDLE_DIR}/" 2>/dev/null || true
cp -f "${OUT_ROOT}/MASTER_ABLATION.md" "${BUNDLE_DIR}/" 2>/dev/null || true
cp -f "${OUT_ROOT}/runner.log" "${BUNDLE_DIR}/" 2>/dev/null || true

if [[ -d "${OUT_ROOT}/tasks" ]]; then
  cp -a "${OUT_ROOT}/tasks" "${BUNDLE_DIR}/"
fi
if [[ -d "${OUT_ROOT}/figures" ]]; then
  cp -a "${OUT_ROOT}/figures" "${BUNDLE_DIR}/"
fi

for f in \
  fix_rate_vs_k.json \
  fix_rate_theory_vs_actual.json \
  fix_rate_theory_table.json \
  joint_strict_vs_independent.json \
  joint_strict_case_id.json \
  rq3_zeroshot_vs_finetuned.json \
  rq1_qwen_api_end2end.json \
  rq1_qwen_api_pipeline.json \
  rq1_pipeline_vs_api_final.json \
  rq2_pipeline_vs_scheme_a.json \
  vision_ablation_b2_slot2.txt \
  vision_ablation_b3_slot3.txt \
  vision_ablation_batch_summary.json \
  vision_ablation_b3_images_only_summary.json
do
  if [[ -f "${OUT_ROOT}/${f}" ]]; then
    cp -f "${OUT_ROOT}/${f}" "${BUNDLE_DIR}/reports/"
  fi
done

(
  cd "${OUT_ROOT}"
  find "${BUNDLE_NAME}" -type f | sort | xargs sha256sum
) > "${BUNDLE_DIR}/SHA256SUMS"

tar -czf "${ARCHIVE}" -C "${OUT_ROOT}" "${BUNDLE_NAME}"
echo "[ablation_bundle] ${ARCHIVE}"
echo "[ablation_bundle] SHA256SUMS in ${BUNDLE_DIR}/SHA256SUMS"

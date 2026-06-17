#!/usr/bin/env bash
# 与 Qwen2.5-VL-7B-Instruct 对标的纯文本基座
set -euo pipefail
DEST="${1:-/root/autodl-tmp/yzy/ori_model_text}"
REPO="Qwen/Qwen2.5-7B-Instruct"

if [[ -f "${DEST}/config.json" ]]; then
  echo "[skip] already exists: ${DEST}"
  exit 0
fi

mkdir -p "${DEST}"
if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate yzy_lora 2>/dev/null || true
fi

echo "[download] ${REPO} -> ${DEST}"
# 国内/隔离环境优先镜像；也可调用前 export HF_ENDPOINT=https://hf-mirror.com
if [[ -z "${HF_ENDPOINT:-}" ]]; then
  if ! curl -sf --connect-timeout 5 https://huggingface.co >/dev/null 2>&1; then
    export HF_ENDPOINT=https://hf-mirror.com
    echo "[download] huggingface.co unreachable, using HF_ENDPOINT=${HF_ENDPOINT}"
  fi
fi
if command -v hf >/dev/null 2>&1; then
  hf download "${REPO}" --local-dir "${DEST}"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "${REPO}" --local-dir "${DEST}" --local-dir-use-symlinks False
else
  python -m huggingface_hub.cli download "${REPO}" --local-dir "${DEST}"
fi
echo "[done] $(du -sh "${DEST}")"

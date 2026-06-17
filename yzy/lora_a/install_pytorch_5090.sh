#!/usr/bin/env bash
# RTX 5090 (sm_120) 需要 CUDA 12.8 版 PyTorch；旧 cu124 会在 GPU 上报
# "no kernel image is available" / QLoRA 权重 CONVERSION 失败。
set -euo pipefail
if [[ -f /root/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate yzy_lora
fi
echo "Upgrading PyTorch (cu128) for RTX 5090 ..."
pip install -U torch==2.7.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -U 'bitsandbytes>=0.45.0'
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(0))
x = torch.zeros(1, device="cuda:0")
print("cuda tensor OK", x.device)
PY
echo "Done. Re-run: cd ~/yzy/lora_a && bash run.sh"

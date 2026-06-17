# 微调模型部署与推理说明

本文档说明在两台机器上如何使用已预留的 **3 个微调模型槽位**，以及如何用 **slot_1** 中已部署的 `lora_a` v1 权重做推理。

---

## 1. 两台服务器与目录约定

| 机器 | SSH | GPU | 基座模型默认路径 |
|------|-----|-----|------------------|
| **5090** | `ssh -p 50346 root@region-9.autodl.pro` | RTX 5090 | `/root/autodl-tmp/yzy/ori_model`（需自行上传，见 §5） |
| **4090D** | `ssh -p 29593 root@connect.bjb2.seetacloud.com` | 4090D（可能无卡开机） | `/root/autodl-tmp/yzy/ori_model`（已有） |

三台逻辑槽位（两台机器路径相同）：

```text
/root/autodl-tmp/yzy/finetuned_models/
├── MANIFEST.md
├── slot_1/          # 当前：lora_a v1（eval 最优 @ step 200）
│   ├── SLOT_INFO.json
│   └── lora_adapter/
├── slot_2/          # 预留（空）
│   └── SLOT_INFO.json
└── slot_3/          # 预留（空）
    └── SLOT_INFO.json
```

### slot_1 当前内容（lora_a v1）

- **任务**：`parquet_line_fix`（双图 + 错误 HTML → `type` + `行号|line_fix`）
- **训练 run**：wandb `su5zdkpk`
- **最优 eval**：step 200，`eval_loss ≈ 1.837`
- **LoRA**：r=16，alpha=32，模块 q/k/v/o + gate/up/down（7 组）
- **权重目录**：`.../slot_1/lora_adapter/`

---

## 2. 环境准备

两台机器建议使用同一 conda 环境（与训练一致，例如 `yzy_lora`）：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora   # 若无环境，见训练机上的 env 说明安装
```

**4090D 机** 已有代码仓库：`/root/yzy`。

**5090 机** 若尚无 `/root/yzy`，可从训练机打包同步，或只拷贝推理所需最小集：

```bash
# 在 5090 上示例（从本机或其它机器 scp）
# scp -r -P 50346 user@train-host:/root/yzy /root/yzy
```

推理依赖：`torch`、`transformers`、`peft`、`bitsandbytes`、`Pillow`、`pyarrow`（仅训练数据需要）。

---

## 3. 命令行推理（推荐）

仓库内脚本：`/root/yzy/scripts/infer_lora_vl.py`。

### 3.1 输入

| 参数 | 含义 |
|------|------|
| `--base-model` | Qwen2.5-VL-7B 基座目录 |
| `--adapter` | LoRA 目录（`slot_1/lora_adapter`） |
| `--html-bug` | 错误 HTML 文本文件 |
| `--image-bug` | 有问题页面截图（PNG/JPG） |
| `--image-fine` | 正确参考截图 |
| `--parse` | 可选，将模型文本解析为 JSON |

### 3.2 4090D 示例（有 GPU 时）

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd /root/yzy

export BASE=/root/autodl-tmp/yzy/ori_model
export ADAPTER=/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter

python scripts/infer_lora_vl.py \
  --base-model "$BASE" \
  --adapter "$ADAPTER" \
  --html-bug /path/to/sample.html \
  --image-bug /path/to/bug.png \
  --image-fine /path/to/fine.png \
  --parse
```

### 3.3 5090 示例

路径相同；**必须先确认** `$BASE` 存在（见 §5）。

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd /root/yzy   # 需先有仓库

python scripts/infer_lora_vl.py \
  --base-model /root/autodl-tmp/yzy/ori_model \
  --adapter /root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter \
  --html-bug /path/to/sample.html \
  --image-bug /path/to/bug.png \
  --image-fine /path/to/fine.png
```

### 3.4 输出格式

模型应输出（不要 markdown 代码块）：

```text
type: <错误类型>
<行号>|<该行应改成的内容>
```

加 `--parse` 时额外打印 JSON，字段：`type`、`line_num`、`line_fix`。

---

## 4. Python 代码内调用（批量 / 服务）

```python
import json
import torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

# 与训练一致的路径
BASE = "/root/autodl-tmp/yzy/ori_model"
ADAPTER = "/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE, quantization_config=bnb, device_map={"": 0}, trust_remote_code=True
)
model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()
processor = AutoProcessor.from_pretrained(BASE, trust_remote_code=True)

# 构造 messages 见 yzy.data.parquet_html_repair.DEFAULT_USER_PROMPT_LINE_FIX
# 推理流程同 scripts/infer_lora_vl.py
```

复用训练侧工具：

- 构造 prompt：`yzy.data.parquet_html_repair`（`DEFAULT_USER_PROMPT_LINE_FIX`、`FIX_PLAN_FORMAT_DOC`）
- 解析输出：`parse_fix_plan(text)`
- 图片注入：`yzy.training.qwen_vl_messages.resolve_message_images_inplace`

---

## 5. 5090 机特别说明（基座模型）

当前 **5090** 上通常 **没有** `/root/autodl-tmp/yzy/ori_model`，仅已拷贝 **LoRA adapter**（约 95MB）。推理时必须同时具备：

1. **基座**：Qwen2.5-VL-7B-Instruct（与训练相同 checkpoint）
2. **adapter**：`finetuned_models/slot_1/lora_adapter`

从训练机拷贝示例：

```bash
# 在训练机执行（示例源路径）
rsync -avz -e "ssh -p 50346" \
  /root/autodl-tmp/yzy/ori_model/ \
  root@region-9.autodl.pro:/root/autodl-tmp/yzy/ori_model/
```

---

## 6. 无 GPU（4090D 无卡模式）

无卡时 **无法加载 4bit 模型**。请：

- 在 AutoDL 控制台改为 **有 GPU** 再开机，或  
- 在 **5090** 上推理，或  
- 使用 API 网关（若后续部署 vLLM/sglang，可另文档说明）。

---

## 7. 槽位 2 / 3 如何使用

将新微调完成的 adapter 目录（含 `adapter_config.json`、`adapter_model.safetensors`、tokenizer 相关文件）整体放入：

```text
/root/autodl-tmp/yzy/finetuned_models/slot_2/lora_adapter/
```

并更新同级 `SLOT_INFO.json`（可参考 `slot_1`）。推理时把 `--adapter` 改为对应路径即可。

---

## 8. 与训练配置对照

| 项 | slot_1（v1）值 |
|----|----------------|
| `data_format` | `parquet_line_fix` |
| `image_max_pixels` | 196608 |
| `max_seq_length` | 16384（训练过滤用；推理注意 HTML 过长） |
| `use_qlora` | 推理同样建议 4bit 基座 + LoRA |

---

## 9. 故障排查

| 现象 | 处理 |
|------|------|
| `CUDA out of memory` | 减小 `--image-max-pixels` 或缩短 HTML |
| `base model not found` | 检查 `ori_model` 路径、5090 是否已上传基座 |
| 输出乱码 / 空 | 确认双图路径正确、HTML 编码 UTF-8 |
| `peft` 加载失败 | adapter 与基座必须为同一 `base_model_name_or_path`（见 `adapter_config.json`） |

---

## 10. 相关路径速查

| 资源 | 4090D | 5090 |
|------|-------|------|
| LoRA slot_1 | `/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter` | 同左 |
| 基座 | `/root/autodl-tmp/yzy/ori_model` | 需自行准备 |
| 推理脚本 | `/root/yzy/scripts/infer_lora_vl.py` | 需同步 `/root/yzy` |
| 完整归档（含 train.log） | 在训练机 `lora_a_release/run_v1_r16_7mod_su5zdkpk` | 可选 rsync |

训练曲线备份：wandb https://wandb.ai/yzhengyu08-sun-yat-sen-university/yzy-lora-a/runs/su5zdkpk

# 微调模型部署与推理说明

本文档说明在两台机器上如何使用已预留的 **3 个微调模型槽位**，以及如何用 **slot_1** 中已部署的 `lora_a` v1 权重做推理。

---

## 1. 两台服务器与目录约定

| 机器 | SSH | GPU | 基座模型默认路径 |
|------|-----|-----|------------------|
| **5090（训练机）** | `ssh -p 31920 root@connect.bjb1.seetacloud.com` | RTX 5090 32GB | `/root/autodl-tmp/yzy/ori_model`（已有） |
| **4090D** | `ssh -p 29593 root@connect.bjb2.seetacloud.com` | 4090D 24GB（可能无卡开机） | `/root/autodl-tmp/yzy/ori_model`（已有） |

> 说明：此前误将 `region-9.autodl.pro:50346` 当作 5090，该机上相关文件已删除；**请以本表为准**。

三台逻辑槽位（两台机器路径相同）：

```text
/root/autodl-tmp/yzy/finetuned_models/
├── MANIFEST.md
├── slot_1/          # 当前：lora_a v1（eval 最优 @ step 200）
│   ├── SLOT_INFO.json
│   └── lora_adapter/
├── slot_2/          # lora_b2_no_type（模块2，strict 45% @ step 1500）
│   ├── SLOT_INFO.json
│   └── lora_adapter/
└── slot_3/          # lora_b3_v3（模块3，strict 57.0% @ step 200，当前生产）
    ├── SLOT_INFO.json
    └── lora_adapter/
```

### slot_1 当前内容（lora_a Plan B）

- **任务**：`parquet_line_fix`（双图 + 错误 HTML → `type` + `行号|line_fix`）
- **训练 run**：wandb [glwtduby](https://wandb.ai/yzhengyu08-sun-yat-sen-university/yzy-lora-a/runs/glwtduby)
- **最优 eval**：step 200，`eval_loss ≈ 1.503`（约 step 400 后 eval 恶化，已手动停训）
- **LoRA**：r=8，alpha=16，dropout=0.15，仅 attn 四模块，lr=5e-5
- **权重目录**：`.../slot_1/lora_adapter/`
- **上一版 v1 归档**：`lora_a_release/run_v1_r16_7mod_su5zdkpk`（勿与当前 slot_1 混淆）

### slot_2（lora_b2_no_type，模块 2 分层定位）

- **任务**：`parquet_b2_localization`（双图 → `target-colour` + `drill`，**无** `defect-type`）
- **最优 eval**：step **1500**，`eval_b2_strict_acc = 0.45`
- **Prompt**：`vision_only_no_type`；推理默认 **colour 约束解码**
- **权重**：`.../slot_2/lora_adapter/`
- **推理脚本**：`scripts/infer_lora_b2_localize_no_type.py`

```bash
python scripts/infer_lora_b2_localize_no_type.py \
  --adapter /root/autodl-tmp/yzy/finetuned_models/slot_2/lora_adapter \
  --from-parquet "/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet" \
  --sample-index 0
```

### slot_3（lora_b3_v3，模块 3 最小化修复）

- **任务**：`parquet_b3_repair`（双图 + CSS 片段 → `<repair>` XML）
- **生产权重**：B3-v3 **step 200**，`eval_b3_strict_acc = 0.570`（独立 100 条复验 56.0%；次优 step 300：49.5%）
- **来源 checkpoint**：`outputs/lora_b3_v3/checkpoint-200`（**勿用**输出根目录 `adapter_model.safetensors`，其与 checkpoint-200 MD5 不一致）
- **迭代摘要**：B3-v0 峰值 46.5%@300 后过拟合；B3-v1 47.0%@400；B3-v2 `new_value` 加权 **阴性**；B3-v3 **r=16 + new×3.5 从基座重训**，strict +10pp
- **Prompt**：`vision_only`；推理默认 **property 约束解码**
- **权重**：`.../slot_3/lora_adapter/`
- **错例分析**：`scripts/analyze_b3_errors.py --adapter .../slot_3/lora_adapter`

```bash
python scripts/analyze_b3_errors.py \
  --adapter /root/autodl-tmp/yzy/finetuned_models/slot_3/lora_adapter \
  --out-dir /tmp/b3_infer_check --max-samples 10
```

---

## 2. 环境准备

两台机器建议使用同一 conda 环境（与训练一致，例如 `yzy_lora`）：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora   # 若无环境，见训练机上的 env 说明安装
```

**5090（bjb1）** 与 **4090D（bjb2）** 均已有代码仓库：`/root/yzy`。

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

### 3.3 5090（bjb1 训练机）示例

```bash
ssh -p 31920 root@connect.bjb1.seetacloud.com
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
cd /root/yzy

python scripts/infer_lora_vl.py \
  --base-model /root/autodl-tmp/yzy/ori_model \
  --adapter /root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter \
  --html-bug /path/to/sample.html \
  --image-bug /path/to/bug.png \
  --image-fine /path/to/fine.png \
  --parse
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

## 5. 5090 与 4090D 的基座模型

两台机器均使用同一基座路径 **`/root/autodl-tmp/yzy/ori_model`**（与训练一致）。推理时需同时具备：

1. **基座**：Qwen2.5-VL-7B-Instruct  
2. **adapter**：`finetuned_models/slot_1/lora_adapter`

若在其他新机器部署，可从 **bjb1** rsync：

```bash
rsync -avz -e "ssh -p 31920" \
  root@connect.bjb1.seetacloud.com:/root/autodl-tmp/yzy/ori_model/ \
  ./ori_model/
rsync -avz -e "ssh -p 31920" \
  root@connect.bjb1.seetacloud.com:/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter/ \
  ./lora_adapter/
```

---

## 6. 无 GPU（4090D 无卡模式）

无卡时 **无法加载 4bit 模型**。请：

- 在 AutoDL 控制台改为 **有 GPU** 再开机，或  
- 在 **5090** 上推理，或  
- 使用 API 网关（若后续部署 vLLM/sglang，可另文档说明）。

---

## 7. 槽位一览

| 槽位 | 模型 | 任务 | 最优 step | 指标 |
|------|------|------|-----------|------|
| slot_1 | lora_a Plan B | line_fix | 200 | eval_loss ≈ 1.503 |
| slot_2 | lora_b2_no_type | B2 分层定位 | 1500 | strict **45%** |
| slot_3 | lora_b3_v3 | B3 最小化修复 | 200 | strict **57.0%**（v3 r=16 赌局胜出） |

更新权重时：将 adapter 放入 `slot_N/lora_adapter/`，并改写同级 `SLOT_INFO.json` 与 `MANIFEST.md`。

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
| `base model not found` | 检查 `ori_model` 路径是否存在 |
| 输出乱码 / 空 | 确认双图路径正确、HTML 编码 UTF-8 |
| `peft` 加载失败 | adapter 与基座必须为同一 `base_model_name_or_path`（见 `adapter_config.json`） |

---

## 10. 相关路径速查

| 资源 | 4090D（bjb2） | 5090（bjb1） |
|------|----------------|--------------|
| LoRA slot_1 | `.../finetuned_models/slot_1/lora_adapter` | 同左 |
| LoRA slot_2（B2） | `.../finetuned_models/slot_2/lora_adapter` | 同左 |
| LoRA slot_3（B3） | `.../finetuned_models/slot_3/lora_adapter` | 同左 |
| 基座 | `/root/autodl-tmp/yzy/ori_model` | 同左 |
| 推理脚本 | `/root/yzy/scripts/infer_lora_vl.py` | 同左 |
| 完整归档（含 train.log） | 可从 bjb1 rsync：`lora_a_release/run_v1_r16_7mod_su5zdkpk` | 本机已有 |

训练曲线备份：wandb https://wandb.ai/yzhengyu08-sun-yat-sen-university/yzy-lora-a/runs/su5zdkpk

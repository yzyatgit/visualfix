# 方案 B 模块 2（分层定位）微调说明

## 数据

- 路径：`/root/autodl-tmp/zbr/dataset-b2/`
- 划分：`train/`、`validation/`、`test/`（7:2:1）
- 关键列：`image-refer`、`image-outline`、`gt-xml`；工程字段 `colour-map`、`parent-selector`、`depth` **默认不进模型 prompt**

## 设计原则（避免方案 A 复现）

| 模式 | 模型可见输入 |
|------|----------------|
| **`vision_only`（默认）** | 仅双图 + `[DIAGNOSE]` 纯视觉指令 |
| **`full`（实验）** | 双图 + depth / parent-selector / colour-map |

切换方式：`lora_b2/config.json` 中 `b2_prompt_mode`，或推理 `--prompt-mode full`。

## 视觉分辨率（vision_only）

实测裁图样本在 `image_max_pixels=524288` 时 `input_ids` 约 **350～1557**（50 条抽检 max=1557），
故 `max_seq_length=4096` 足够；相对方案 A 的 196608 提高约 **2.67×** 以保留 outline 细节。

## 训练

```bash
# 5090 训练机
cd /root/yzy/lora_b2
bash run.sh --dry_run          # 数据就绪后先校验
bash run.sh                    # 开训
```

配置：`lora_b2/config.json`

- `data_format`: `parquet_b2_localization`
- 选模：`eval_b2_strict_acc`（XML 三字段全对）
- 分解指标：`eval_b2_target_colour_acc`、`eval_b2_drill_acc`、`eval_b2_defect_type_acc`

## 脚本

| 脚本 | 用途 |
|------|------|
| `scripts/inspect_b2_parquet.py` | 检查 schema / 样本 |
| `scripts/infer_lora_b2_localize.py` | 推理（`vision_only` / `full`） |
| `scripts/vision_ablation_b2.py` | 正常图 vs 无关图消融 |

## 推理示例

```bash
python scripts/infer_lora_b2_localize.py \
  --adapter /root/autodl-tmp/yzy/outputs/lora_b2/checkpoint-XXX \
  --from-parquet "/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet" \
  --sample-index 0 \
  --prompt-mode vision_only
```

## 代码入口

- 数据：`yzy/data/parquet_b2_localization.py`
- 评测回调：`yzy/training/b2_localization_eval_callback.py`
- 训练：`yzy/lora_b2/train.py` → `yzy/training/run_train.py`

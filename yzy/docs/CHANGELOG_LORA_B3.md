# 方案 B 模块 3（最小化修复）微调说明

## 数据

- 路径：`/root/autodl-tmp/zbr/dataset-b3/`
- 划分：train 98,840 / validation 28,240 / test 14,120
- 关键列：`image_bug`、`image_fine`、`css_snippet`、`candidates`、`gt_repair_xml`

## B3-v0 设计

| 项 | 默认 |
|----|------|
| `b3_prompt_mode` | `vision_only`（**无** defect_type、candidates 列表） |
| `b3_constrain_property` | `true`（解码时 property ∈ candidates） |
| 选模 | `eval_b3_strict_acc`（property + old + new 全对） |

后续消融：`with_type` prompt、`full` prompt、关闭 property 约束、prompt 显式列 candidates。

## 训练

```bash
cd /root/yzy/lora_b3
bash run.sh --dry_run
bash run.sh
```

## 脚本

| 脚本 | 用途 |
|------|------|
| `scripts/inspect_b3_parquet.py` | 检查 schema / prompt 预览 |
| `yzy/data/parquet_b3_repair.py` | 数据加载与 strict 比较 |
| `yzy/training/b3_repair_eval_callback.py` | 生成式 eval |

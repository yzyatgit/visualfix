# lora_a 改造记录：加权训练 loss + strict 评测

> 记录时间：2026-06-03  
> 任务：`parquet_line_fix`（双图 + 错误 HTML → `type` + `行号|line_fix`）  
> 关联讨论稿：[LOSS_AND_METRICS_DISCUSSION.md](./LOSS_AND_METRICS_DISCUSSION.md)

---

## 1. 背景与目标

此前 **Plan B**（`r=8`、仅 attn 四模块、`lr=5e-5`）在约 **step 200** 达到最优 `eval_loss≈1.503`，但：

- `eval_loss`（token CE）与业务指标「能否按行修好」不对齐；
- 后期易出现 train loss 继续下降、eval loss 回升的过拟合。

本轮在 **不改变数据格式与 QLoRA 基座方案** 的前提下，做两类改造：

| 阶段 | 内容 | 是否可微 |
|------|------|----------|
| **A** | eval 时增加生成式 **strict** 指标 | 否 |
| **B** | 训练时对 `type` / `line_num` / `line_fix` 片段 **加权 CE** | 是 |

并统一用 **`eval_strict_acc`** 驱动早停、Top-K 留存、`load_best_model_at_end`。

---

## 2. 训练基线（Plan B，未改）

`lora_a/config.json` 中 LoRA / 优化相关项保持 Plan B：

- `lora_r=8`，`lora_alpha=16`，`lora_dropout=0.15`
- `target_modules`: `q_proj`, `k_proj`, `v_proj`, `o_proj`（无 MLP LoRA）
- `learning_rate=5e-5`
- `loss_type=chunked_nll`（TRL 分块 CE，省显存）
- `eval_steps` / `save_steps` = **100**

数据与路径：

- 训练：`/root/autodl-tmp/zbr/train/**/*.parquet`（约 4 万行）
- 验证：`/root/autodl-tmp/zbr/validation/*.parquet`
- 基座：`/root/autodl-tmp/yzy/ori_model`
- 输出：`/root/autodl-tmp/yzy/outputs/lora_a`
- W&B 项目：`yzy-lora-a`

---

## 3. 阶段 A：strict 评测（已实现）

### 3.1 指标定义

在每次 `Trainer.evaluate` 之后，对验证集子集（默认 **100 条**）做 **真实 `generate`**，再与标签对比：

**`strict_acc`（日志键 `eval_strict_acc`）**：以下全部满足为 1，否则为 0：

1. `parse_fix_plan(pred)` 成功；
2. `type` 与标签 strip 后精确相等；
3. `line_num` 列表与标签 **长度相同、顺序相同、每个整数相等**；
4. 每条 `line_fix` 与标签 strip 后 **精确相等**（整行替换语义）。

分解指标（报告用）：

- `eval_parse_rate`
- `eval_type_acc`
- `eval_line_num_acc`
- `eval_line_fix_acc`
- `eval_strict_samples`（实际评测条数）

实现：`yzy/training/line_fix_metrics.py`、`yzy/training/line_fix_strict_eval_callback.py`。

### 3.2 与原有 eval 的关系

| 项目 | 训练 eval（CE） | strict eval |
|------|-----------------|-------------|
| 样本数 | `max_eval_samples=500` | `max_strict_eval_samples=100` |
| 方式 | 有 label 的前向算 loss | 无 label 生成再规则对比 |
| 指标 | `eval_loss` 等 | `eval_strict_acc` 等 |

`eval_loss` **仍会记录**，仅作参考；**选模不再以它为准**。

### 3.3 配置项

```json
"enable_line_fix_strict_eval": true,
"max_strict_eval_samples": 100,
"strict_eval_max_new_tokens": 512,
"metric_for_best_model": "eval_strict_acc",
"greater_is_better": true
```

### 3.4 Callback 顺序

`run_train.py` 中回调注册顺序（**必须**）：

1. `LineFixStrictEvalCallback` — 在 `on_evaluate` 里写入 `eval_strict_acc`
2. `EarlyStoppingCallback`
3. `SaveTopKEvalCheckpoints`

`SFTTrainer` 创建后，对带 `_trainer` 的回调执行 `cb._trainer = trainer`（修复 Top-K 曾报「无 trainer」的问题）。

---

## 4. 阶段 B：加权训练 loss（已实现）

### 4.1 思路

保持 **chunked_nll** 与自回归 CE，对 assistant 回复中不同 **字符区间** 映射到 token，再乘权重：

| 片段 | 默认权重 | 说明 |
|------|----------|------|
| `type:` 行 | 1.25 | 格式入口 |
| 行号 + `\|` | 2.5 | 行号错代价大 |
| `line_fix` 正文 | 1.0 | 补丁内容 |
| 其它 | 1.0 | 换行等 |

配置：

```json
"enable_line_fix_weighted_loss": true,
"line_fix_loss_weights": {
  "type": 1.25,
  "line_num": 2.5,
  "line_fix": 1.0,
  "other": 1.0
}
```

### 4.2 代码路径

1. `line_fix_loss_weights.py` — 按 assistant 文本字符区间生成 per-token 权重；
2. `qwen25_vl_collate.py` — batch 中增加 `loss_weights`；
3. `chunked_weighted_ce.py` — 在 TRL 已 patch 的 `chunked_nll` forward 上，当存在 `loss_weights` 时走加权分块 CE。

`enable_line_fix_weighted_loss=true` 时，`run_train.py` 强制 `loss_type=chunked_nll`。

### 4.3 Patch 目标（与 TRL 对齐）

加权 patch 打在 **`model.get_base_model()`**（PEFT 时为内层 `Qwen2_5_VLForConditionalGeneration`），**不是** `PeftModel` 外壳：

- 避免 `PeftModel.base_model` 走完整 CausalLM 路径导致没有 `last_hidden_state`；
- VLM decoder 固定用 **`self.model`**（多模态栈，含 vision 注入）。

输出类型使用 `@dataclass` 的 `_ChunkedWeightedOutput`（含 `num_correct_tokens` 等，与 TRL `_ChunkedCELMHeadOutput` 一致）。

---

## 5. 新增与修改的文件

### 5.1 新增

| 文件 | 作用 |
|------|------|
| `training/line_fix_metrics.py` | strict / 分解指标解析与聚合 |
| `training/line_fix_strict_eval_callback.py` | eval 后生成式 strict 评测 |
| `training/line_fix_loss_weights.py` | assistant 文本 → token 权重 |
| `training/chunked_weighted_ce.py` | 加权 chunked CE patch |
| `tests/test_line_fix_metrics.py` | 指标单测 |
| `tests/test_line_fix_loss_weights.py` | 权重映射单测 |
| `scripts/infer_lora_vl.py` | LoRA + 双图 line_fix 推理脚本 |

### 5.2 修改

| 文件 | 改动摘要 |
|------|----------|
| `training/run_train.py` | 注册 strict / 早停 / Top-K；加权 patch；callback `_trainer` 注入 |
| `training/qwen25_vl_collate.py` | 可选产出 `loss_weights` |
| `training/qwen_vl_messages.py` | 新增 `filter_generate_inputs()` |
| `lora_a/config.json` | 开启 strict、加权 loss、选模指标等 |
| `scripts/infer_lora_vl.py` | generate 前过滤 processor 多余键 |

### 5.3 文档

| 文件 | 说明 |
|------|------|
| `docs/LOSS_AND_METRICS_DISCUSSION.md` | 阶段 A/B 设计讨论（已标实现状态） |
| `docs/FINETUNED_MODEL_INFERENCE.md` | 推理与 slot 说明（既有） |
| **本文** | 本轮改造与排错汇总 |

---

## 6. 启动与排错记录（5090 / bjb1）

训练入口：`~/yzy/lora_a/run.sh`（tmux 会话 `train2`）。

### 6.1 导入与 patch 问题（已修）

| 现象 | 处理 |
|------|------|
| `cannot import name 'Version' from 'packaging'` | 改为 `from packaging.version import Version` |
| `cannot import name 'BaseModelOutputWithPast' from 'transformers'` | 从 `transformers.modeling_outputs` 导入 |
| `Qwen2_5_VLCausalLMOutputWithPast` 无 `last_hidden_state` | patch 目标改为 `get_base_model()`，VLM 用 `self.model` |
| `CausalLMOutputWithPast.__init__() got unexpected keyword 'num_correct_tokens'` | `_ChunkedWeightedOutput` 增加 `@dataclass` |

### 6.2 step 100 eval 崩溃（已修）

**现象**：第一次 eval 后进程退出；日志类似：

```
ValueError: model_kwargs ... ['mm_token_type_ids'] are not used by the model
KeyError: metric_for_best_model 'eval_strict_acc' not found in evaluation metrics
```

**原因**：

1. TF 5.8 的 processor 会产出 `mm_token_type_ids`，但 `generate()` 不接受；
2. strict eval 异常被捕获后未写入 `eval_strict_acc`，Trainer 选最优指标时 KeyError。

**处理（第一轮）**：

- `qwen_vl_messages.filter_generate_inputs()` — generate 前去掉 `mm_token_type_ids`；
- strict callback 失败时 `metrics.setdefault("eval_strict_acc", 0.0)` 兜底（防止 KeyError）。

**影响**：第一次跑到 step 100 的 run（`ma8bijxm`）**无 checkpoint**，修复后 **从 step 0 重开**（`u93k7qpx`）。

### 6.4 strict eval 仍失败：generate 与 chunked patch 冲突（2026-06-03 晚）

**现象**：训练能跑到 step 300+，但每次 eval 日志为 `ERROR line_fix strict eval 失败`，`eval_strict_acc` 恒为 0；W&B 无真实 strict 曲线。

```
RuntimeError: Expected size ... [28, 4305] but got: [28, 2153]
```

**原因**：`model.generate()` 仍经 TRL/加权 patch 的 forward，与 KV cache / 长序列 VLM 不兼容。

**处理（第二轮，需停训后重跑/续训）**：

- `chunked_weighted_ce.py`：缓存 `_yzy_hf_forward`；无 `labels`/`loss_weights` 时走 HF 原版 forward；
- `line_fix_strict_eval_callback.py`：`hf_forward_for_generation` 上下文 + eval 前 `gradient_checkpointing_disable()`；
- **删除** `checkpoint-eval-top*`（按 `strict_acc=0` 选出，无效）。

**续训建议**：`resume_from_checkpoint` 指向 `checkpoint-300`；`eval_steps=50`，`early_stopping_patience=20`，`max_strict_eval_samples=200`（降低 strict 方差）。

### 6.3 日志中期望看到的行

```
INFO 已启用 line_fix strict eval（max_samples=100）
INFO 已启用 line_fix 加权训练 loss（weights=...）
INFO 已启用早停：...（metric=eval_strict_acc）
INFO 已启用 eval Top-2 留存（metric=eval_strict_acc）
...
INFO line_fix strict eval (n=100): strict_acc=... parse_rate=...
```

---

## 7. 推理与模型槽位（未因本轮改动）

生产推理仍走：

- `/root/autodl-tmp/yzy/finetuned_models/slot_{1,2,3}/lora_adapter/`
- 文档：`docs/FINETUNED_MODEL_INFERENCE.md`

**当前 slot_1** 仍为上一轮 **Plan B @ step 200**（`eval_loss≈1.503`），归档：

- `lora_a_release/run_plan_b_r8_attn_glwtduby`

本轮 weighted+strict 训练 **结束后** 若 strict_acc 更优，再手动更新 slot 与 `MANIFEST`。

---

## 8. 服务器与环境

| 角色 | SSH |
|------|-----|
| **5090 训练机** | `ssh -p 31920 root@connect.bjb1.seetacloud.com` |
| 4090D | `ssh -p 29593 root@connect.bjb2.seetacloud.com` |

Conda 环境：`yzy_lora`（Python 3.12，transformers **5.8.0**）。

---

## 9. 快速对照：改前 vs 改后

| 项目 | 改前（Plan B） | 改后（本轮） |
|------|----------------|--------------|
| 训练 loss | 均匀 token CE | 按 type/行号/line_fix **加权** CE |
| 选模指标 | `eval_loss`（越小越好） | `eval_strict_acc`（越大越好） |
| eval 内容 | 仅 CE（500 条） | CE + **生成 strict**（100 条） |
| 早停 / Top-K | 看 `eval_loss` | 看 `eval_strict_acc` |

---

## 10. 后续建议

1. 关注 **step 100+** 的 `eval_strict_acc` 曲线是否与 `eval_loss` 背离；
2. 若 strict 长期为 0，先查生成截断（`strict_eval_max_new_tokens`）与解析失败样本；
3. 训练收敛后对比 Plan B slot_1，再决定是否替换 `finetuned_models/slot_1` 并写 `MANIFEST`。

# line_fix 任务：Loss 与评测指标改造讨论稿

> 状态：**阶段 A 已实现**（`LineFixStrictEvalCallback` + `line_fix_metrics`）。当前生产权重：**Plan B @ step 200**（`eval_loss≈1.503`）。

## 背景

- **训练目标**：`assistant_only` + token CE（`chunked_nll`）。
- **业务目标**：可解析的 `type` + 正确的 `行号|line_fix`。
- **现象**：`eval_loss` 在 ~200 step 最优，之后 train↓ eval↑；与「能否修好行」不对齐。

---

## 原则：训练 loss 与报告 metric 分开设计

| 层级 | 作用 | 是否必须可微 |
|------|------|----------------|
| **训练 loss** | 反向传播 | 是（或近似梯度） |
| **验证 metric** | 早停、Top-K、写报告 | 否（规则 + 解析即可） |

**优先建议**：先上 **metric + 早停**，再考虑改训练 loss。

---

## 阶段 A：只加评测（已实现）

配置项（`config.json`）：

- `enable_line_fix_strict_eval`: 默认 `true`
- `max_strict_eval_samples`: 默认 `100`（每次 eval 额外生成评测，与 `max_eval_samples` 的 CE eval 独立）

日志字段：`eval_strict_acc`、`eval_parse_rate`、`eval_type_acc`、`eval_line_num_acc`、`eval_line_fix_acc`。

**选模 / 早停 / Top-K**（`config.json`）：`metric_for_best_model = eval_strict_acc`，`greater_is_better = true`（不再用 `eval_loss` 选 checkpoint）。`eval_loss` 仍会记录，仅作参考。

代码：`yzy/training/line_fix_metrics.py`、`yzy/training/line_fix_strict_eval_callback.py`。

---

## 阶段 A 规格（实现依据）

在 `eval` 回调中对生成结果（或 teacher-forced 标签对比）计算：

### A1. 严格样本准确率 `strict_acc`

1. `parse_fix_plan(pred)` 失败 → 0。
2. `type` 与标签精确匹配（trim 后）。
3. `line_num` 列表与标签 **长度相同且逐行相等**（顺序敏感，与数据标注一致时再定）。
4. 每条 `line_fix` 与标签 **精确匹配**（或 HTML 实体归一化后匹配）。

全部满足 → 1，否则 0。

**用途**：报告主指标；`metric_for_best_model` 可改为 `strict_acc`（`greater_is_better=true`）。

### A2. 分解指标（报告用）

- `parse_rate`：能解析的比例。
- `type_acc`、`line_num_acc`、`line_fix_acc`（可单行 macro）。
- `line_num_mae`：仅对「行数相同」样本，按位置或最优匹配算平均绝对误差（**不作主 loss**）。

### A3. 与「一律算 0」的关系

- **整句 0/1** = `strict_acc`，适合对外承诺「修对才算对」。
- 内部分解指标避免「其实行号都对，只差一个字符」却显示 0% 的误解。

**实现成本**：中等（eval 时 `generate` 或已有 logits 解码 + `parse_fix_plan`）。  
**风险**：eval 变慢（需生成）；可固定 `max_eval_samples=200` 做快检。

---

## 阶段 B：训练 loss 加权（已实现）

配置：

- `enable_line_fix_weighted_loss`: `true`
- `line_fix_loss_weights`: `type=1.25`, `line_num=2.5`, `line_fix=1.0`（`chunked_nll` 上按 token 加权）

代码：`line_fix_loss_weights.py`（按字符区间映射 token）、`chunked_weighted_ce.py`（加权 chunked CE）、`qwen25_vl_collate.py`（产出 `loss_weights`）。

---

## 阶段 B（设计说明）：训练 loss 微调（仍用 CE，改权重）

保持自回归 CE，但对 assistant 片段 **按 token 掩码加权**：

| 片段 | 建议权重 | 理由 |
|------|----------|------|
| `type: ...` | 1.0～1.5 | 格式入口 |
| 行号数字 + `\|` | 2.0～3.0 | 行号错代价大 |
| `line_fix` 正文 | 1.0 | 内容 |
| 其它（换行等） | 0.5 | |

在 `qwen25_vl_collate` / loss 里乘 `token_weights`，**仍完全可微**。

**优点**：不改生成架构；强调行号。  
**缺点**：权重需调；不能保证 parse 失败为 0。

---

## 阶段 C：非 CE 主 loss（慎重）

### C1. 行号 MSE + 内容 loss

- 需 **decode → 解析出行号** 再算 MSE → **不可微**，只能作 metric 或 RL。
- 行数不一致时要 **匹配算法**（匈牙利 / 按序），复杂。

**结论**：适合 **离线分析**，不适合替代 CE 除非加 **专用 classification head**。

### C2. 格式错 / 行号错 → loss = 常数

- 训练时不可微；可作 **reward**（RLHF/DPO 对偏好对）。

**结论**：第二阶段再考虑。

### C3. 编辑距离 / BLEU  on line_fix

- 评测有用；训练需 soft-DTW 等，成本高。

---

## 推荐路线图

```mermaid
flowchart LR
  A[阶段A: strict_acc 评测] --> B[阶段B: 加权 CE]
  B --> C[阶段C: RL 或 约束解码 可选]
```

1. **本周**：实现 `compute_metrics` + eval 生成，`strict_acc` 进 wandb；Top-K 可按 `strict_acc` 存盘（与 `eval_loss` 并行）。
2. **下一轮训练**：阶段 B 加权 CE；早停看 `strict_acc`。
3. **若 strict_acc 仍早翘**：查数据噪声、标注一致性，再考虑 C。

---

## 已确认 / 待确认

### 已确认（2026-06）

- **行号（`line_num`）**：**必须完全正确**。下游将 **直接按行号改代码/HTML**，行号错 = 改错行 = 失败。
  - 评测：`line_num` 列表与标签 **长度相同、顺序相同、每个整数相等**。
  - 可选辅助指标：`line_num_mae` 仅作分析，**不作达标依据**。

### 待确认（建议默认）

在「按行实施修改」前提下，推荐其余规则如下（实现 `strict_acc` 时采用）：

2. **多条修正**：**漏一条或多一条 → strict 样本 = 0**（与标签条数不一致即失败）。
3. **`line_fix`**：与标签 **归一化后逐条精确匹配**（至少 `strip`；是否统一引号/空白待抽样后定）。内容错 = 该行补丁错。
4. **`type`**：与标签 **精确匹配**（`strip` 后）；若后续统计为封闭小集合可改为集合内匹配。

**`strict_acc` 定义（拟采用）**：`parse` 成功 ∧ `type` 对 ∧ `line_num` 全对 ∧ 每条 `line_fix` 对 → 1，否则 0。

---

## 当前权重索引

| 版本 | 归档路径 | slot_1 |
|------|----------|--------|
| v1 r16 7模块 | `lora_a_release/run_v1_r16_7mod_su5zdkpk` | 已被 Plan B 替换 |
| **Plan B** | `lora_a_release/run_plan_b_r8_attn_glwtduby` | **两台服务器 slot_1** |

推理路径不变：`finetuned_models/slot_1/lora_adapter`。

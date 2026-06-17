# lora_a 本轮训练报告（加权 loss + strict 评测）

> **Run ID（W&B）**：[`572ubnzn`](https://wandb.ai/yzhengyu08-sun-yat-sen-university/yzy-lora-a/runs/572ubnzn)  
> **训练窗口**：2026-06-03 22:21 ～ 2026-06-04（约 11.3h，至 step 1050 结束）  
> **结论**：**应停止/已停止本轮**；未优于训练基线 Plan B，strict 全程为 0，不宜作为生产 checkpoint。  
> **方案 A（端到端）关键发现**：视觉消融表明模型**几乎未利用截图**，主要按 HTML 文本做模板匹配——见 §7.3、§11。

关联文档：[CHANGELOG_LORA_A_WEIGHTED_STRICT.md](./CHANGELOG_LORA_A_WEIGHTED_STRICT.md)、[LOSS_AND_METRICS_DISCUSSION.md](./LOSS_AND_METRICS_DISCUSSION.md)

---

## 1. 是否应该停止此轮训练？

### 1.1 结论（2026-06-04）

| 问题 | 答案 |
|------|------|
| 是否还要接着训？ | **否** |
| 当前状态 | **已结束**（非手动 kill）：step **1050/5000**，`epoch≈0.21` |
| 停止原因 | **EarlyStopping**：`metric_for_best_model=eval_strict_acc` 全程 **0**，`patience=20` × `eval_steps=50` → 约 20 次 eval 无提升后停训 |
| 是否保留为 slot_1？ | **否**；继续用 Plan B（`eval_loss≈1.503 @200`）直至有新 run 明确优于基线 |

### 1.2 依据摘要

1. **`eval_strict_acc` 从 step 50 到 1050 恒为 0**（200 条/次 strict eval）。
2. **`eval_loss` 未优于 Plan B**：本轮最低约 **1.527@50**，Plan B 约 **1.503@200**；后期多在 **1.59～1.72**。
3. **抽检（checkpoint-200，8 条）**：格式可解析，但预测塌缩为 **`type: 布局错位` + 约 10 行**，与 gold（多为 **样式异常** + 真实行号）不符。
4. **Top-K 无效**：`checkpoint-eval-top1/2` 对应 step 50/100，仅因 strict 全 0 占位。
5. **继续训到 5000 的预期收益低**：早停已说明 strict 长期无改善；CE 后期亦无明确上升趋势。

---

## 2. 训练配置（最终生效）

配置文件：`/root/yzy/lora_a/config.json`（重开 run，**无** `resume_from_checkpoint`）

### 2.1 模型与 LoRA（Plan B 基线）

| 项 | 值 |
|----|-----|
| 基座 | `/root/autodl-tmp/yzy/ori_model`（Qwen2.5-VL-7B） |
| 训练方式 | QLoRA 4bit NF4 + double quant |
| `lora_r` / `alpha` / `dropout` | 8 / 16 / 0.15 |
| `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| `learning_rate` | 5e-5 |
| `max_seq_length` | 16384 |
| `skip_overlong_samples` | true |
| `loss_type` | `chunked_nll` |
| `loss_mode` | `assistant_only` |

### 2.2 本轮新增（A + B）

| 项 | 值 |
|----|-----|
| `enable_line_fix_strict_eval` | true |
| `max_strict_eval_samples` | 200 |
| `eval_steps` | **50**（原 Plan B 为 100） |
| `early_stopping_patience` | **20** |
| `metric_for_best_model` | `eval_strict_acc`（`greater_is_better=true`） |
| `enable_line_fix_weighted_loss` | true |
| `line_fix_loss_weights` | type=1.25, line_num=2.5, line_fix=1.0, other=1.0 |

### 2.3 数据路径

| 用途 | 路径 |
|------|------|
| 训练 | `/root/autodl-tmp/zbr/train/**/*.parquet`（约 **4 万** 行） |
| 验证 | `/root/autodl-tmp/zbr/validation/*.parquet` |
| CE eval 子集 | 前 **500** 条（`max_eval_samples`） |
| 输出 | `/root/autodl-tmp/yzy/outputs/lora_a` |
| 归档（坏 strict 历史） | `lora_a_run_broken_strict_20260603_223000` 等 |

### 2.4 环境与启动

| 项 | 值 |
|----|-----|
| 机器 | AutoDL 5090，`ssh -p 31920 root@connect.bjb1.seetacloud.com` |
| Conda | `yzy_lora`（transformers **5.8.0**） |
| 入口 | `tmux train2` → `cd /root/yzy/lora_a && bash run.sh` |
| W&B 项目 | `yzy-lora-a` |

---

## 3. 数据与任务格式

- **任务**：`parquet_line_fix` — 输入错误 HTML + 双图（bug / fine），输出修复方案文本。
- **标签格式**（`FIX_PLAN_FORMAT_DOC`）：

```text
type: <错误类型>
<行号>|<该行应改成的内容>
```

- **strict 规则**：type 精确匹配；`line_num` 列表等长同序同值；每条 `line_fix` strip 后全文一致。

用户 prompt 使用默认 `DEFAULT_USER_PROMPT_LINE_FIX` + 内嵌格式说明（`user_prompt_template: null`）。

---

## 4. 训练过程与指标

### 4.1 生命周期

1. **首次 run（`ma8bijxm` / `u93k7qpx`）**：strict eval 因 `mm_token_type_ids` / chunked patch 失败，step 100 崩溃或 strict 恒 0。
2. **重开 run（`572ubnzn`）**：修复 strict generate；归档旧 `outputs/lora_a`；**从 step 0 重训**。
3. **结束**：step **1050**，`train_loss≈0.456`（聚合），`train_runtime≈40510s`。

### 4.2 eval_loss（CE，500 条）

| step | eval_loss | mean_token_accuracy |
|------|-----------|---------------------|
| 50 | **1.527** | 0.7515 |
| 100 | 1.611 | 0.7496 |
| 150 | 1.536 | 0.7724 |
| 200 | 1.543 | 0.7850 |
| 350 | **1.722** | 0.7859 |
| 500 | 1.605 | 0.7890 |
| 750 | **1.592** | 0.7886 |
| 1000 | 1.637 | 0.7932 |
| 1050 | 1.651 | 0.7912 |

**对比 Plan B @200**：`eval_loss≈1.503` → 本轮 **更差**。

### 4.3 strict eval（200 条生成 / 次）

| step | strict_acc | parse_rate | type | line_num | line_fix |
|------|------------|------------|------|----------|----------|
| 50～1050 | **0.000** | 0.86～1.0 | 0.09～0.12 | 0～0.04 | 0.03～0.12 |

观察：

- **parse** 多数为 1.0，600/1050 降至 ~0.88（格式开始不稳定）。
- **line_fix 分解** 可达 ~11%，但与 type/行号 **几乎从不同时全对** → strict 仍为 0。
- **type_acc** 未随训练明显上升，后期略 **下降**。

### 4.4 存档 checkpoint

| 路径 | 说明 |
|------|------|
| `checkpoint-900` / `checkpoint-1000` | 常规 save_steps=100 |
| `checkpoint-eval-top1` | step 50，**strict=0 占位** |
| `checkpoint-eval-top2` | step 100，**strict=0 占位** |

**不建议**使用 eval-top 目录作为最终模型。

---

## 5. 遇到的问题与修复

| # | 现象 | 原因 | 处理 |
|---|------|------|------|
| 1 | 启动 ImportError `packaging.Version` | TF 5.8 导入路径 | `packaging.version.Version` |
| 2 | ImportError `BaseModelOutputWithPast` | 顶层不再导出 | 从 `modeling_outputs` 导入 |
| 3 | step 100 KeyError `eval_strict_acc` | strict 失败 + 未写入 metric | 过滤 `mm_token_type_ids`；失败时兜底 0 |
| 4 | strict `RuntimeError` KV 维度 | generate 走 chunked/加权 patch | `hf_forward_for_generation` + 无 label 走 HF forward |
| 5 | strict 全程 0 但训练很久 | 早停指标 strict 无提升 | 已在 1050 自动停；**下轮改早停策略** |
| 6 | Top-K 无意义 | 全 0 并列 | 勿用 eval-top；下轮 strict>0 前用 eval_loss 选模 |

---

## 6. 原因分析

### 6.1 为何 strict 恒为 0？

1. **指标极严**：任一 type / 行号 / 任一行 line_fix 错 → 整句 0。
2. **模型塌缩**：抽检见高频模板 **`布局错位` + ~10 行**，与标签（如 **样式异常** + 真实行号）系统性偏离。
3. **视觉未参与（§7.3）**：同一 HTML 下换无关截图输出不变 → 模型主要按 **代码文本** 套模板，无法按图区分样本。
4. **type 学不会**：全程 `type_acc≈10%`，且 pred 类别高度集中。
5. **自回归顺序**：生成先写 type 再写行号；type 错则后续很难 strict 全对。
6. **训练仍早停**：strict 无提升 → 仅 1050 step（约 0.21 epoch），数据未充分遍历。

### 6.2 为何 eval_loss 不如 Plan B？

- 加权 CE 改变梯度分配，未带来 CE 泛化收益。
- 同样 LoRA 容量与 lr，可能叠加 **过拟合训练流**（train loss ~0.32，eval CE ~1.6+）。
- 与 Plan B 相比多了 strict 开销与更密 eval（50 step），训练节奏不同但非主因。

### 6.3 数据：type 分布（全量统计）

| 集合 | 总量 | type 分布（各 **25%** 均衡） |
|------|------|------------------------------|
| **训练** | 40,000 | 布局错位 / 尺寸失调 / 层叠错误 / 样式异常 各 10,000 |
| **验证** | 10,000 | 四类各 2,500 |

结论：

- **不是**「训练集只有布局错位」；四类均衡。
- 模型在验证前 20 条上 **19/20 仍预测「布局错位」**，说明 **未学会按样本区分 type**，而是塌缩到单一类别（略好于随机 25% 的 type_acc≈10%～12%）。
- strict eval 取验证集 **前 200 条**（iterable 顺序），与全量 25% 分层不一定一致；但 GPU 20 条已与 CPU 8 条一致，问题可复现。

### 6.4 改 prompt 能否救本轮？

- **parse_rate≈1** → 格式说明已够。
- 更可能需：**type 词表对齐**、**标注质检**、**早停/选模策略调整**，而非再加长 prompt。

---

## 7. 抽检记录

### 7.1 CPU 抽检（训练中，checkpoint-200，8 条）

- 日志：`/root/autodl-tmp/yzy/outputs/lora_a/strict_sample_debug.log`
- 结果：**8/8 parse_ok**，**0/8 strict**；pred 多为 `布局错位` + 行 10 附近。

### 7.2 GPU 抽检（训练结束后，`checkpoint-1000`，20 条）

| 聚合 | 值 |
|------|-----|
| strict | **0/20** |
| parse | **19/20**（95%） |
| type | **2/20**（10%） |
| line_num | **0/20** |
| line_fix（列表全对） | **1/20**（5%） |

预测 `type` 分布（parsed JSON）：

- **`布局错位`：19/20**
- 1 条解析失败（`type: null`）

与 CPU@ckpt200 的 8 条结论一致：**塌缩到「布局错位」模板**；`checkpoint-1000` 未改善。

文件：

- `/root/autodl-tmp/yzy/outputs/lora_a/strict_sample_gpu_ckpt1000.txt`
- `/root/autodl-tmp/yzy/outputs/lora_a/strict_sample_gpu_ckpt1000.log`

命令：

```bash
python scripts/sample_strict_debug.py \
  --adapter /root/autodl-tmp/yzy/outputs/lora_a/checkpoint-1000 \
  --device cuda -n 20 \
  --out /root/autodl-tmp/yzy/outputs/lora_a/strict_sample_gpu_ckpt1000.txt
```

### 7.3 视觉消融（方案 A 是否「在看图」）

**目的**：同一错误 HTML，仅替换双图（正确 vs 完全无关），若生成几乎不变 → 模型未学会利用视觉，只是在根据代码文本做模式匹配。

**模型**：训练代号 **Plan B** 生产权重（`slot_1/lora_adapter`，`best_eval_step=200`，`eval_loss≈1.503`）——对应论文 **方案 A** 的当前最佳端到端 checkpoint，**不是**下文 §11 的 Pipeline **方案 B**。

| 条件 | 输入图片 | 预测（摘要） |
|------|----------|----------------|
| 正常 | 本样本 bug + fine | `布局错位`，行 10，`margin: auto;` |
| 乱序 | val index **500** 的 bug + index **1500** 的 fine | **与正常完全相同** |
| Gold | — | `样式异常`，行 13、21，`color: #000` |

**结果**：`原文完全相同: True`，`解析后 JSON 完全相同: True`。

**解读**：

1. 换两张无关截图后输出一字不差 → **当前微调 VLM 在端到端任务上几乎没用视觉信号**。
2. 两组预测均偏离 gold，且塌缩为「布局错位」模板 → 与 §6、§7 抽检一致。
3. 这是 **方案 A（端到端）的结构性瓶颈**：单步同时要「看图找差异 + 读全量 HTML 定因 + 写补丁」，模型走了捷径（只读 HTML）；**调超参、加权 loss、strict 指标无法从根本上解决**。

复现：

```bash
cd /root/yzy/lora_a && python ../scripts/vision_ablation.py \
  --adapter /root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter \
  --sample-index 0 --wrong-bug-index 500 --wrong-fine-index 1500 \
  --out /root/autodl-tmp/yzy/outputs/vision_ablation_plan_b_step200.txt
```

脚本：`scripts/vision_ablation.py`；日志：`/root/autodl-tmp/yzy/outputs/vision_ablation_plan_b_step200.txt`。

---

## 8. 与训练基线 Plan B 对照

| 维度 | Plan B（归档 `run_plan_b_r8_attn_*`） | 本轮 weighted+strict |
|------|--------------------------------------|----------------------|
| 选模 | `eval_loss` | `eval_strict_acc` |
| eval 频率 | 100 step | 50 step |
| CE @200 | ~1.503 | ~1.543 |
| strict @200 | 未系统评测 | 0 |
| 生产 slot_1 | **在用** | **不替换** |

> **命名说明**：表中「Plan B」指 LoRA 训练配置（attn 四模块、r=8 等）。论文 **方案 A** = 端到端修复（本节 lora_a 任务）；论文 **方案 B** = Pipeline（§11）。

---

## 9. 后续建议（下一轮，仍属方案 A）

1. **早停**：strict 长期为 0 时改看 **`eval_loss`**，或增大 patience / 关闭早停直至有 strict 信号。
2. **选模**：`strict_acc>0` 前用 **eval_loss + 人工抽检**；禁用全 0 的 eval-top。
3. **数据**：type 四类已均衡（见 §6.3）；重点查行号/line_fix 标注与 strict 取样代表性。
4. **Prompt**：若 type 封闭，写入 **合法 type 列表**。
5. **实验**：加权权重保持温和（2.5/1.25/1.0）；极端 100:10:1 不推荐。
6. **方案 A 上限**：在视觉消融成立前提下，继续堆端到端数据/权重收益有限；若业务要可靠修复，应并行验证 **方案 B（Pipeline）**（§11）。

---

## 10. 方案 A vs 方案 B：Pipeline 能否规避当前问题？

项目设计了两套路线（与训练代号 Plan A/B **无关**）：

| | **方案 A：端到端修复** | **方案 B：Pipeline** |
|---|------------------------|----------------------|
| 结构 | 单步 VLM：错误图 + 参考图 + **全量错误代码** → 直接输出补丁 | **模块 2 分层定位** + **模块 3 最小化修复** |
| VLM 负担 | 视觉差异 + DOM/代码根因 + 行级补丁 **一步完成** | 拆成「比颜色框」与「改一小段 CSS」 |
| 工程 | 最简 | 颜色编码 DOM 遍历 + 查表得元素路径 |

### 10.1 方案 A 已暴露的问题（本轮 + 消融）

- strict 恒 0、type 塌缩为「布局错位」。
- **视觉消融**：无关图与正确图 → **相同输出** → 模型主要在读 **HTML 全文**，未建立图文对齐。
- 根因：任务里 **代码信息量过大**，模型可忽略图仍降低训练 loss；且要同时学定位+分类+改写，监督稀疏、目标冲突。

### 10.2 方案 B **有可能**规避的部分

**能缓解的（与消融、设计一致）：**

1. **降低「用 HTML 猜答案」的捷径**  
   - 模块 2：输入是 **带颜色 outline 的截图对**，输出是 **颜色 ID / 层级判断**，不必附带整页 HTML；VLM 任务更接近「哪块颜色和参考不一致」——与其在消融里被忽略的「全页语义」不同。  
   - 定位结果由 **颜色→DOM 查表** 确定性得到，**不要求模型从代码反推行号**，避免端到端里最难的跨模态映射。

2. **缩小模块 3 的文本与决策空间**  
   - 只喂 **模块 2 截出的 CSS 片段 + 问题类型**，不再给全量错误 HTML；即使视觉仍弱，**搜索空间从整文件降到数行属性**，更贴近「最小化补丁」定义。  
   - 若模块 2 已对准元素，模块 3 失败时至少错误可定位为「属性选错」而非「整页模板塌缩」。

3. **复杂度与可调试性**  
   - 分层定位 $O(\log N)$，每轮 VLM 只看当前层颜色框，视觉负荷更集中。  
   - Pipeline 可 **分阶段评测**（颜色选对率、元素路径准确率、补丁 strict），不必像方案 A 一样一个 strict 指标全否。

**不能自动保证的（仍需单独验证）：**

1. **模块 2/3 的 VLM 仍可能不看图**——若训练数据仍附带过长文本，或损失仍可由文本捷径满足，消融实验应对 **模块 2（仅图+颜色说明）**、**模块 3（图+短 CSS）** 各做一遍。  
2. **模块 2 颜色编码 + 渲染** 的工程与标注成本；VLM 在密集 outline 下是否仍能稳定比色。  
3. **误差传播**：模块 2 指错颜色 → 模块 3 再强也无用；Pipeline 总延迟高于单步。

### 10.3 结论与建议

| 问题 | 方案 B 是否更可能解决 |
|------|------------------------|
| 端到端忽略视觉、只读 HTML | **较可能**（模块 2 弱化/去掉全量代码；任务更「纯视觉」） |
| type/行号/补丁联合塌缩 | **较可能**（分阶段监督与确定性查表） |
| 单模型一步学完 VisualFix | **不保证**；需为模块 2、3 分别微调并做消融 |
| 实现与运维成本 | **更高**（渲染、遍历、多 checkpoint） |

**综合判断**：按当前方案 A 结论，**继续调端到端超参难以突破**；**方案 B 在设计上针对的就是「VLM 做擅长的视觉比对 + 工程做 DOM/代码映射」**，与消融发现的问题 **对齐**，**值得作为主线推进**，但必须在 **模块 2 单独训练/评测 + 视觉消融** 上证明 VLM 确实在用图，而不能默认 Pipeline 一定有效。

方案 A 的 **对照基线价值** 仍然成立：本轮证明「领域数据 + 单步 QLoRA」**不足以**让 7B VLM 自动完成 CSS 视觉修复，这本身是有价值的 **负向/边界结果**，可支撑论文中方案 B 的动机。

---

## 11. 文件索引

| 文件 | 说明 |
|------|------|
| `lora_a/config.json` | 本轮配置 |
| `outputs/lora_a/checkpoint-1000` | 末段常规 checkpoint |
| `outputs/lora_a/strict_sample_debug.log` | CPU 8 条抽检 |
| `outputs/lora_a/strict_sample_gpu_ckpt1000.txt` | GPU 抽检报告 |
| `outputs/vision_ablation_plan_b_step200.txt` | 方案 A 视觉消融（slot_1 @200） |
| `scripts/vision_ablation.py` | 正常图 vs 无关图对比脚本 |
| `wandb/run-20260603_222130-572ubnzn` | 完整训练日志 |

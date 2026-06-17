# VisualFix 消融实验全记录

> **最后更新**：2026-06-17  
> **执行环境**：AutoDL RTX 5090（`connect.bjb1.seetacloud.com:31920`）  
> **产物根目录**：`/root/autodl-tmp/yzy/outputs/ablation_study/`  
> **本机镜像**：`/root/autodl-tmp/yzy/outputs/ablation_study/`（C2 等已同步）

本文档汇总**已完成**消融实验的数据与路径，并标注**进行中 / 不可用**项。详细方法论见 `ABLATION_RESULTS.md`、`yx_ablation/docs/PIPELINE.md`。

---

## 0. 状态图例

| 标记 | 含义 |
|------|------|
| ✅ | 已完成，数据可信 |
| 🔄 | 进行中 |
| ⏸ | 已暂停，有 checkpoint 可续跑 |
| ❌ | 早期试探 / 配置过时，**不得写入正式结论** |

---

## 1. 冻结生产权重

| 槽 | 模块 | checkpoint | L1 strict（选模） |
|----|------|------------|-------------------|
| slot_1 | 方案 A 端到端 `line_fix` | Plan B @step 200 | **0%**（strict 评测） |
| slot_2 | B2 分层定位 | `no_type@1500` | **45%**（训练日志峰值） |
| slot_3 | B3 CSS 修复 | `v3@200` | **57%**（训练日志峰值） |

路径：
- B2：`/root/autodl-tmp/yzy/finetuned_models/slot_2/lora_adapter`
- B3：`/root/autodl-tmp/yzy/finetuned_models/slot_3/lora_adapter`

生产约定：B2 `vision_only_no_type`；B3 `vision_only`；**均不传 defect_type**。

---

## 2. 指标定义

| 指标 | 说明 |
|------|------|
| **strict_acc** | 生成结果与金标全字段完全匹配的比例 |
| **Fix Rate@K** | L2 系统评测：`max_iterations=K` 且像素 verify 通过的比例 |
| **联合 strict** | 同一条样本 B2 strict ∧ B3 strict 同时成立 |
| **same_parsed** | 视觉消融：换无关双图后解析 JSON 是否不变（越低越依赖视觉） |

---

## 3. L1 离线消融（`yzy/`，✅ 已完成）

实现：`scripts/analyze_*`、`pipeline_joint_strict.py`、`vision_ablation_*`、`vlm_api_client.py`。**不经过 Playwright Pipeline**。

### 3.1 RQ3：零样本 vs 微调 vs API vs 纯文本

**数据源**：`rq3_zeroshot_vs_finetuned.json`（16 条）

| 任务 ID | 模块 | split | n | strict | 备注 |
|---------|------|-------|---|--------|------|
| A4_zeroshot_b2_vlm | B2 | val | 200 | **7.0%** | 零样本 VLM |
| A4_zeroshot_b3_vlm | B3 | val | 200 | **4.0%** | 零样本 VLM |
| A5_b3_text_zeroshot_50 | B3 | val | 50 | **2.0%** | 纯文本 |
| A5_b3_text_zeroshot_200 | B3 | val | 200 | **2.5%** | 纯文本 |
| B1b_b2_validation | B2 | val | 200 | **41.0%** | QLoRA |
| B2b_b3_validation | B3 | val | 200 | **57.5%** | QLoRA（生产） |
| B1_b2_stratified | B2 | **test** | 200 | **60.0%** | QLoRA |
| B2_b3_stratified | B3 | **test** | 200 | **60.0%** | QLoRA |
| D1_api_vlm_b2 | B2 | val | 200 | **32.0%** | API `qwen-vl-max` |
| D2_api_vlm_b3 | B3 | val | 200 | **5.5%** | API `qwen-vl-max` |
| D3_api_36_b2 | B2 | val | 200 | **31.0%** | API `qwen3.6-plus` |
| D3_api_36_b3 | B3 | val | 200 | **7.5%** | API `qwen3.6-plus` |

**B2 分项（代表性）**

| 实验 | strict | colour | drill |
|------|--------|--------|-------|
| A4 零样本 | 7.0% | 13.5% | 28.0% |
| B1b 微调 val | 41.0% | 54.0% | 52.5% |
| B1 微调 test | 60.0% | 67.5% | 70.5% |

**B3 分项（代表性）**

| 实验 | strict | property | old_value | new_value |
|------|--------|----------|-----------|-----------|
| A4 零样本 | 4.0% | 79.0% | 28.0% | **4.0%** |
| B2b 微调 val | 57.5% | 92.0% | 70.5% | 58.0% |
| B2 微调 test | 60.0% | 91.0% | 74.0% | 60.5% |

**结论**：QLoRA 相对零样本 **6–15×**；相对 API 大模型 B2 **+9~10pp**，B3 **数量级领先**（API 常猜对 property 但 new_value 极低）。

### 3.2 RQ5：B3 Prompt 消融（非生产对照）

| 任务 ID | n | strict | 结论 |
|---------|---|--------|------|
| B3_prompt_with_type | 50 | 62.0% | 小样本波动 |
| B3_prompt_with_type_200 | 200 | **56.0%** | 低于生产 57.5% |
| B3_A3_prompt_candidates | 200 | **52.0%** | candidates 写入 prompt 反而降分 |
| B3_A4_no_constrain_property | 200 | **57.5%** | 与生产一致，约束无害 |

### 3.3 RQ5：视觉消融

| 实验 | 产物 | 结果 |
|------|------|------|
| A6 B2 单条 | `vision_ablation_b2_slot2.txt` | 换乱序图 → 输出改变 |
| A6 B3 单条 | `vision_ablation_b3_slot3.txt` | 换乱序图 → 输出不变（该样本已错） |
| B4 批量 B2/B3 | `vision_ablation_batch_summary.json` | B2 **same_parsed 0%**（10/10）；B3 **80%**（含 CSS 片段） |
| B4b B3 仅双图 | `vision_ablation_b3_images_only_summary.json` | B3 **same_parsed 20%**（2/10） |

**结论**：B2 强依赖双图；B3 需 **双图 + CSS 片段** 互补。

### 3.4 RQ4：FR-L1 联合 strict

| 实验 | 配对方式 | n | B2 | B3 | **联合 strict** | 产物 |
|------|----------|---|-----|-----|-----------------|------|
| FR-L1 index | `pair_mode=index` | 200 | 41.0% | 57.5% | **19.5%** | `joint_strict_vs_independent.json` |
| FR-L1 case-id | `selector\|propagation` 硬配对 | 200 | 43.0% | 26.0% | **10.5%** | `joint_strict_case_id.json` |

补充：
- 同批独立乘积 41%×57.5% ≈ **23.6%**；占位 45%×57% = **25.7%**
- case-id 配对跳过未匹配 **1317** 条后取 200；**不宜作主 headline**

### 3.5 理论 Fix Rate 表（A9）

`fix_rate_theory_table.json`：独立乘积 \(p_{round}=0.257\)

| K | 理论 Fix Rate |
|---|---------------|
| 1 | 25.7% |
| 5 | 77.3% |
| 10 | 94.8% |

L1 联合外推（\(p=19.5\%\)，仍假定各轮 i.i.d.）：

| K | 外推 Fix Rate |
|---|---------------|
| 1 | 19.5% |
| 5 | 66.2% |
| 10 | 88.6% |

### 3.6 方案 A 端到端（L1，✅）

| 指标 | 数值 |
|------|------|
| strict @200 | **0%** |
| 视觉消融 | 换无关截图后输出完全一致 |
| 结论 | 作为 RQ2 对照基线；不支持端到端路线 |

---

## 4. L2 系统消融（`yx_ablation/`，Playwright + 模型池）

### 4.1 ✅ C2：Fix Rate@K（正式测试集）

| 项 | 内容 |
|----|------|
| 任务 ID | `C2_fr_l2_fixrate` / `a_test_block20_20260613_220035` |
| 测试集 | `dataset-a_test` 分层随机 200 条（`pipeline_eval_a_test.jsonl`） |
| 调度 | block=20，块内 K=1→5→10 交错 |
| 完成时间 | 2026-06-15 |

**主结果**（`fix_rate_vs_k.json`）

| K | fixed | Fix Rate |
|---|-------|----------|
| 1 | 9/200 | **4.5%** |
| 5 | 20/200 | **10.0%** |
| 10 | 34/200 | **17.0%** |

**vs L1 联合外推**

| K | L2 实测 | L1 外推 | 独立乘积上界 |
|---|---------|---------|--------------|
| 1 | 4.5% | 19.5% | 25.7% |
| 5 | 10.0% | 66.2% | 77.3% |
| 10 | 17.0% | 88.6% | 94.8% |

**按缺陷类型（K=10，无 err）**

| defect_type | fixed | rate |
|-------------|-------|------|
| 布局错位 | 12/49 | 24.5% |
| 样式异常 | 9/50 | 18.0% |
| 尺寸失调 | 7/50 | 14.0% |
| 层叠错误 | 6/49 | 12.2% |

**多轮轨迹（198 条无 err case）**

| 模式 (K1,K5,K10) | case 数 | 含义 |
|------------------|---------|------|
| (F,F,F) | 163 | 三轮全败 |
| (F,T,T) | 13 | K=1 败，K≥5 成 |
| (F,F,T) | 14 | 仅 K=10 成 |
| (T,T,T) | 7 | 三轮都成 |
| (T,F,F) | 1 | 仅 K=1 成 |

- 至少一个 K 修成功：**36/200**（18%）
- 首次成功 @K=1/5/10：**8 / 13 / 14**；从未成功：**163**

**工程耗时**（`timing_summary.json`）

| K | mean | median | cases/h |
|---|------|--------|---------|
| 1 | 53s | 17s | 67 |
| 5 | 208s | 83s | 17 |
| 10 | 345s | 149s | 10 |

全批墙钟约 **33.6h**（600 runs + 31s warmup）。

**异常**：4 条 DOM err（`scheme_a_0`、`scheme_a_113` 各 K=5/K=10）。

**产物路径**

```
/root/autodl-tmp/yzy/outputs/ablation_study/a_test_block20_20260613_220035/
├── fix_rate_vs_k.json          # 主结果
├── fix_rate_theory_vs_actual.json
├── timing_summary.json
├── records.jsonl               # 600 条
└── checkpoint.json
```

打包：`a_test_c2_block20_final.tar.gz`

**中间快照**（block 0–5，PPT 用）：`a_test_block20_interim_blocks0-5/`

| K | 中间 Fix Rate（120 cases） |
|---|---------------------------|
| 1 | 4.2% |
| 5 | 7.6% |
| 10 | 16.1% |

### 4.2 ❌ 旧版 L2 有序前 200 条（legacy）

| 目录 | 说明 |
|------|------|
| `n200_20260612_191122` | `part_0` 有序前 200，K=10 约 66/200 时终止；**有序偏差大，仅作 legacy** |

---

## 5. L2 API / 方案对照（✅ 已完成，2026-06-17）

### 5.1 ✅ A1：Qwen API 端到端（RQ1）

| 项 | 内容 |
|----|------|
| 目录 | `a_test_a1_api_end2end_followup_20260615_091317` |
| 状态 | ✅ 完成 |
| 配置 | n=200，`strategy=end_to_end`，`provider=api`，$K{=}1$ |
| **Fix Rate** | **4.0%**（8/200） |

### 5.2 ✅ A2：Qwen API 全 Pipeline（RQ1）

| 项 | 内容 |
|----|------|
| 目录 | `a_test_a2_api_pipeline_followup_20260615_091317` |
| 状态 | ✅ 完成（2026-06-17） |
| 配置 | n=200，`strategy=pipeline`，`provider=api`，$K{=}5$ |
| **Fix Rate** | **20.5%**（41/200） |
| 墙钟 | $\sim$19.2h |

### 5.3 ✅ C3：微调 Pipeline vs 方案 A（RQ2）

| 项 | 内容 |
|----|------|
| 目录 | `a_test_c3_pipeline_vs_a_followup_20260615_013834` |
| 状态 | ✅ 完成（2026-06-17 09:27） |
| 配置 | Pipeline K=5 + 方案 A end_to_end 各 200 条 |
| **Fix Rate** | 微调 Pipeline **10.0%**（20/200）；方案 A **0%**（0/200） |

---

## 6. 不可用 / 早期试探（❌）

| 产物 | 原因 |
|------|------|
| `rq1_qwen_api_end2end.json` | A1 smoke n=20，yx 早期试探 |
| `rq1_qwen_api_pipeline.json` | A2 smoke n=20 |
| `rq1_pipeline_vs_api_final.json` | 依赖未跑通的 L2 |
| `ablation_study_20260610/reports/fix_rate_vs_k.json` | 旧 yx 试探 |

**不得将上述 JSON 写入课程报告正式结论。**

---

## 7. 按研究问题（RQ）速查

| RQ | 问题 | 已完成数据 | 主数字 |
|----|------|------------|--------|
| **RQ1** | vs Qwen API 系统级 | L1 D1–D3 ✅；L2 A1/A2 ✅ | A1 4.0%；A2 20.5%@K=5；L1 API B2 32%/B3 5.5% |
| **RQ2** | 方案 A vs Pipeline | L1 A strict=0 ✅；C3 ✅ | C3：Pipeline 10.0% vs A 0%@K=5 |
| **RQ3** | 微调 vs 零样本/文本/API | A4/A5/B1/B2/D1–D3 ✅ | 微调 6–15× 零样本 |
| **RQ4** | 多轮 Fix Rate@K | FR-L1 ✅；**C2 ✅** | 联合 19.5%；**L2：4.5/10/17%** |
| **RQ5** | 视觉 / prompt 必要性 | A6/B4/B4b/B3 prompt ✅ | B2 same_parsed 0%；B3 双图+CSS |

---

## 8. 产物索引

```
/root/autodl-tmp/yzy/outputs/ablation_study/
├── rq3_zeroshot_vs_finetuned.json       # RQ3 汇总（16 条）
├── joint_strict_vs_independent.json     # FR-L1 index 19.5%
├── joint_strict_case_id.json            # FR-L1 case-id 10.5%
├── fix_rate_theory_table.json           # 理论曲线
├── vision_ablation_batch_summary.json
├── vision_ablation_b3_images_only_summary.json
├── run_checkpoint.json                  # manifest 任务状态
├── figures/                             # 9 张自动图
├── ablation_study_20260612.tar.gz       # L1 打包
│
├── a_test_block20_20260613_220035/      # ✅ C2 正式结果
├── a_test_block20_interim_blocks0-5/    # C2 中间快照
├── a_test_a1_api_end2end_followup_*/    # ✅ A1 4.0%
├── a_test_a2_api_pipeline_followup_*/   # ✅ A2 20.5%
└── a_test_c3_pipeline_vs_a_followup_*/  # ✅ C3 10%/0%
```

**相关文档**

| 文件 | 内容 |
|------|------|
| `yzy/docs/ABLATION_RESULTS.md` | L1 详细解读（2026-06-12） |
| `yx_ablation/docs/PIPELINE.md` | L2 Pipeline / C2/C3 方法论 |
| 本文档 | **全实验一览 + 数据表** |

---

## 9. 报告撰写建议

1. **L1 主数字**：B2/B3 val **41%/57.5%**，test **60%/60%**，联合 strict **19.5%**
2. **L2 主数字**：C2 Fix Rate@1/5/10 = **4.5% / 10% / 17%**；A1 **4.0%**；A2 **20.5%**@K=5；C3 **10.0% / 0%**@K=5
3. **勿混用**：L1 strict ≠ L2 Fix Rate；独立乘积 77% @K=5 不是 L2 预期
4. **引用路径**：正式结论仅引用 ✅ 标记产物

---

*生成说明：L1 数据来自 `rq3_zeroshot_vs_finetuned.json`、`joint_strict_*.json` 等；L2 C2 来自 `a_test_block20_20260613_220035` 全量 600 runs 统计。*

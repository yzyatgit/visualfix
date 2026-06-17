# VisualFix 消融实验结果汇总

> **run_id**: `ablation_20260610`  
> **执行环境**: AutoDL RTX 5090（`connect.bjb1.seetacloud.com:31920`）  
> **产物根目录**: `/root/autodl-tmp/yzy/outputs/ablation_study/`  
> **调度配置**: `yzy/scripts/ablation_manifest.yaml` + `yzy/scripts/ablation_runner.py`  
> **最后更新**: 2026-06-12（5090 补跑 pending 消融完成）

---

## 0. 重要边界：`yx` 与 `yzy`

| 代码库 | 范围 | 消融状态 |
|--------|------|----------|
| **`yzy/`** | 训练、L1 离线评测（`analyze_*`、`pipeline_joint_strict`、`vision_ablation_*`） | **已完成**（见下文 Track B + Track A 的 L1 部分） |
| **`yx/`** | 系统架构：`backend/` Pipeline、Playwright 渲染、DashScope API 接线、`cases/`、L2 批量评测 | **一律未跑通** |

**凡依赖 `yx` 目录下架构的实验（含 Qwen API 端到端/Pipeline、`batch_api_eval.py`、`batch_pipeline_eval.py`、`export_pipeline_cases.py` → `yx/cases/` 等），当前均视为未完成，不得开始实施或重跑，亦不得将既有 JSON 产物写入正式结论。**

早期在 `yx` 上试跑产生的 `rq1_qwen_api_*.json` 等文件仅作占位，Fix Rate 数字**不可采纳**。

---

## 1. 实验范围说明

本次**可信**消融包为 **`yzy` L1 离线模块评测**（生成式 strict）+ 理论 Fix Rate 表 + 单条/批量视觉消融。**所有 L2 / API / 系统 Pipeline 实验均阻塞于 `yx` 未跑通。**

| 轨道 | 含义 | 状态 |
|------|------|------|
| **Track A** | 零样本、理论表、视觉消融（**`yzy` 脚本**） | **L1 部分已完成** |
| **Track A（yx）** | Qwen API、`batch_api_eval`、Playwright Pipeline | **未跑通，禁止启动** |
| **Track B** | 冻结 `slots_final` 的微调评测与 FR-L1 联合 strict | **已完成** |
| **Track C** | `yx_ablation` 系统级 Fix Rate@K、方案 A vs B | **C2 批跑进行中**（n=200）；C3 待 C2 完成 |

### 1.1 冻结生产权重（`slots_final`）

| 模块 | slot | checkpoint | validation 选模 strict |
|------|------|------------|------------------------|
| **B2** 分层定位 | `slot_2` | `no_type@1500` | 45%（训练日志峰值） |
| **B3** CSS 修复 | `slot_3` | `v3@200` | 57%（训练日志峰值） |

权重路径：

- B2: `/root/autodl-tmp/yzy/finetuned_models/slot_2/lora_adapter`
- B3: `/root/autodl-tmp/yzy/finetuned_models/slot_3/lora_adapter`

### 1.2 与线上一致的输入/输出约定

消融与生产 Pipeline **均不含「错误类型」字段**：

- **B2**：`prompt_mode=vision_only_no_type`，输出 XML **无** `<defect-type>`
- **B3**：`prompt_mode=vision_only`，输入 **无** `defect_type`；仅双图 + CSS 片段

`B3_prompt_with_type` 为对照实验，**非生产配置**。

### 1.3 指标定义

- **strict_acc**：生成结果解析后与金标**全字段完全匹配**的比例
- **B2 分项**：`colour_acc`（target-colour）、`drill_acc`（drill 层级）
- **B3 分项**：`property_acc`、`old_value_acc`、`new_value_acc`
- **same_parsed**（视觉消融）：正常双图 vs 换无关双图后，解析 JSON 是否相同；**越低**表示模型越依赖图像

---

## 2. 任务完成状态

| 任务 ID | RQ | 状态 | 说明 |
|---------|-----|------|------|
| `A0_download_text_model` | RQ3 | done | 下载 Qwen2.5-7B 纯文本基座 |
| `A1_api_rq1_smoke` | RQ1 | **blocked（yx）** | 依赖 `yx/backend`；**勿跑** |
| `A2_api_pipeline_smoke` | RQ1 | **blocked（yx）** | 同上；历史 JSON 不可信 |
| `A4_zeroshot_b2_vlm` | RQ3 | done | B2 零样本 VLM，val，n=200 |
| `A4_zeroshot_b3_vlm` | RQ3 | done | B3 零样本 VLM，val，n=200 |
| `A5_b3_text_zeroshot_50` | RQ3 | done | B3 纯文本零样本，val，n=50 |
| `A6_vis_b2` | RQ5 | done | B2 单条视觉消融 |
| `A6_vis_b3` | RQ5 | done | B3 单条视觉消融 |
| `A9_theory_fix_rate` | RQ4 | done | 理论 Fix Rate 曲线 |
| `B1_b2_stratified` | RQ3 | done | B2 微调，**test**，n=200 |
| `B2_b3_stratified` | RQ3 | done | B3 微调，**test**，n=200 |
| `B1b_b2_validation` | RQ3 | done | B2 微调，**validation**，n=200 |
| `B2b_b3_validation` | RQ3 | done | B3 微调，**validation**，n=200 |
| `B3_prompt_with_type` | RQ5 | done | B3 + defect-type prompt，val，n=50 |
| `B4_vision_batch` | RQ5 | done | B2/B3 批量视觉消融，各 10 index |
| `B5_rq3_summary` | RQ3 | done | 零样本 vs 微调汇总 JSON |
| `FR_L1_joint_strict` | RQ4 | done | B2∧B3 联合 strict，index 配对 n=200 |
| `D1_api_vlm_b2` | RQ3 | done | API `qwen-vl-max` n=200，strict **32%** |
| `D2_api_vlm_b3` | RQ3 | done | API `qwen-vl-max` n=200，strict **5.5%** |
| `D3_api_36_b2` | RQ3 | done | `qwen3.6-plus` n=200，strict **31%** |
| `D3_api_36_b3` | RQ3 | done | `qwen3.6-plus` n=200，strict **7.5%** |
| `C2_fr_l2_fixrate` | RQ4 | **blocked（yx）** | `yx/scripts/batch_pipeline_eval.py` |
| `C3_rq2_pipeline_vs_a` | RQ2 | **blocked（yx）** | 同上 |
| `C4_rq1_final` | RQ1 | **blocked（yx）** | 依赖 A1/A2/C2；**勿汇总** |
| `A5_b3_text_zeroshot_200` | RQ3 | done | B3 纯文本，val，n=200，strict **2.5%** |
| `B3_prompt_with_type_200` | RQ5 | done | +defect-type prompt，n=200，strict **56%** |
| `B3_A3_prompt_candidates` | RQ5 | done | prompt 显式列 candidates，n=200，strict **52%** |
| `B3_A4_no_constrain_property` | RQ5 | done | 无 property 解码约束，n=200，strict **57.5%** |
| `B4b_vision_b3_images_only` | RQ5 | done | 无 CSS 仅双图；`same_parsed` **20%**（有 CSS 时 80%） |
| `FR_L1_joint_strict_case_id` | RQ4 | done | case-id 配对 n=200，联合 strict **10.5%**（见 §3.6） |

检查点文件：`outputs/ablation_study/run_checkpoint.json`  
**补跑命令（5090，2026-06-12 已完成）**：`bash scripts/queue_yzy_pending_ablations.sh`  
打包：`ablation_study_20260612.tar.gz`；图表：`figures/`（9 张）

---

## 3. 核心结果一览

### 3.0 D1–D3：API 大模型 vs QLoRA（`yzy` L1，已完成）

与微调组使用**同一套 user prompt + `format_doc` XML 契约**（`row_to_messages_*`），API 侧另加简短 **system**；`qwen3.6-plus` 设 `enable_thinking=false`。实现：`scripts/vlm_api_client.py`（**不跑 yx Pipeline**）。

**四档对比（validation，n=200，strict）**

| 模块 | 本地 7B 零样本 | API vl-max | API 3.6-plus | **QLoRA** |
|------|----------------|------------|--------------|-----------|
| **B2** | 7% | 32% | 31% | **41%** |
| **B3** | 4% | 5.5% | 7.5% | **57.5%** |

**B3 分项（解释 strict 差距）**

| 方案 | property | new_value | strict |
|------|----------|-----------|--------|
| 3.6-plus | 85% | 9% | 7.5% |
| vl-max | 90.5% | 5.5% | 5.5% |
| QLoRA | 92% | **58%** | **57.5%** |

**结论**：在相同 prompt 与 strict 下，**7B QLoRA 稳定优于通用 API 大模型**（B2 +9~10pp；B3 数量级差距）。API 能猜对 property，但 **new_value 精确对齐**仍需领域监督——这是方案 B「任务分解 + 微调」的核心论据。

产物：`tasks/D1_api_vlm_b2`、`D2_api_vlm_b3`、`D3_api_36_b2`、`D3_api_36_b3`；`rq3_zeroshot_vs_finetuned.json`（**16 条**）。

### 3.1 RQ3：微调 vs 零样本（`rq3_zeroshot_vs_finetuned.json`）

| 实验 | 模块 | 数据 split | n | strict | 相对零样本倍数 |
|------|------|------------|---|--------|----------------|
| A4 零样本 VLM | B2 | validation | 200 | **7.0%** | 1× |
| A4 零样本 VLM | B3 | validation | 200 | **4.0%** | 1× |
| A5 纯文本 | B3 | validation | 50 | **2.0%** | — |
| A5 纯文本 | B3 | validation | 200 | **2.5%** | 与 VLM 零样本同量级 |
| B1b 微调 | B2 | validation | 200 | **41.0%** | ~5.9× |
| B2b 微调 | B3 | validation | 200 | **57.5%** | ~14.4× |
| B1 微调 | B2 | **test** | 200 | **60.0%** | ~8.6× |
| B2 微调 | B3 | **test** | 200 | **60.0%** | ~15× |
| B3 + defect-type | B3 | validation | 50 | **62.0%** | 非生产；小样本波动 |
| B3 + defect-type | B3 | validation | 200 | **56.0%** | 非生产；**低于**生产 57.5% |
| B3 + candidates prompt | B3 | validation | 200 | **52.0%** | 非生产 |
| B3 无 constrain | B3 | validation | 200 | **57.5%** | 与生产一致 |

> **注意**：validation（41%/57.5%）用于选模与部署决策；**test**（60%/60%）为 held-out 泛化。写报告时应并列给出，勿混用。B3 生产配置为 `vision_only` + `constrain_property`，**优于** defect-type / candidates prompt 对照。

### 3.2 分项准确率

**B2 定位**

| 实验 | split | strict | colour | drill |
|------|-------|--------|--------|-------|
| A4 零样本 | val | 7.0% | 13.5% | 28.0% |
| B1b 微调 | val | 41.0% | 54.0% | 52.5% |
| B1 微调 | test | 60.0% | 67.5% | 70.5% |

**B3 修复**

| 实验 | split | strict | property | old_value | new_value |
|------|-------|--------|----------|-----------|-----------|
| A4 零样本 | val | 4.0% | 79.0% | 28.0% | **4.0%** |
| A5 纯文本 | val | 2.0% / **2.5%** | — | — | —（n=50 / n=200） |
| B2b 微调 | val | 57.5% | 92.0% | 70.5% | 58.0% |
| B2 微调 | test | 60.0% | 91.0% | 74.0% | 60.5% |
| B3 + type prompt | val | 62.0% / **56.0%** | — | — | —（n=50 / n=200） |
| B3 + candidates | val | **52.0%** | — | — | — |
| B3 无 constrain | val | **57.5%** | — | — | 与 B2b 一致 |

**解读要点**：

- 零样本 B3 常猜对 `property`（79%）但 `new_value` 几乎全错（4%），与 B3-v3 对 `new_value` 加权训练策略一致
- B2 validation strict（41%）略低于训练日志峰值 45%，可能来自 200 条子集采样与 eval step 差异

### 3.3 RQ4：联合 strict 与理论 Fix Rate

**FR-L1 离线联合**（`joint_strict_vs_independent.json`）

| 指标 | 数值 |
|------|------|
| 配对方式 | `pair_mode=index`，validation 前 200 行 |
| 同批 B2 strict | **41.0%** |
| 同批 B3 strict | **57.5%** |
| **联合 strict（B2∧B3）** | **19.5%** |
| 同批独立乘积 41%×57.5% | ≈ **23.6%** |
| 固定占位乘积 45%×57% | **25.7%** |
| Δ（联合 − 占位乘积） | **−6.1 pp** |

配对假设：B2 validation 共 33116 行、B3 共 28240 行；本实验假设**前 200 个全局 index 语义对齐**。该实验为离线模块串联，**不含** Playwright 色块注入。

**FR-L1 case-id 硬配对**（`joint_strict_case_id.json`，2026-06-12）

| 指标 | 数值 |
|------|------|
| 配对键 | `target_selector\|propagation` ↔ `selector\|propagation` |
| 扫描 B2 行（配对前） | 5000（报告用）；配对时跳过未匹配 **1317** 条后取 **n=200** |
| 键覆盖率（5000 行扫描） | 匹配率 **19.8%**；唯一匹配 **2.6%** |
| 同批 B2 strict | **43.0%** |
| 同批 B3 strict | **26.0%** |
| **联合 strict** | **10.5%** |
| Δ vs 占位乘积 25.7% | **−15.1 pp** |

**不宜将 10.5% 作主 headline**：配对键并非数据集真 case-id，大量 B2 行无法对齐 B3；**主结论仍用 index 配对 19.5%**，case-id 结果仅说明「硬配对键选择」的重要性。

**理论 Fix Rate 曲线**（`fix_rate_theory_table.json` / L2 `fix_rate_theory_vs_actual.json`）

报告须区分**两条基准**，勿将独立乘积当作 L2「应达线」：

| 基准 | \(p_{\text{round}}\) | K=1 | K=5 | K=10 | 用途 |
|------|---------------------|-----|-----|------|------|
| **独立乘积**（p_B2×p_B3，占位 45%×57%） | 25.7% | 25.7% | 76.0% | 94.3% | 乐观上界；B2/B3 **不独立**时达不到 |
| **L1 联合 strict**（index 配对，**主对照**） | **19.5%** | 19.5% | **66.2%** | 88.6% | 更接近「一轮 B2∧B3 同时 strict」 |

独立乘积公式：\(P(\text{fix@K}) = 1 - (1 - p_{B2} p_{B3})^K\)。联合外推将 \(p\) 换为 L1 联合 strict **19.5%**，并**再假定 K 轮相互独立**（环境变量 `ABLATION_P_JOINT_ROUND=0.195`）。

**两处假设均常被违反**：① B2∧B3 非边际独立（联合 19.5% < 乘积 25.7%）；② 同一 case 多轮修复**非 i.i.d.**（难易度固定、排除路径确定性换目标、早停），故 \(1-(1-p)^K\) 对 **K≥2 只是弱外推**，实测 Fix Rate@5 可**低于** 66% 仍正常。报告以 **实测 @1/@5/@10 曲线** 为主结论；@5 低于外推值不等于 Pipeline 失败。

L2 实测 Fix Rate@K：**进行中**（`yx_ablation` C2，`n=200`，`k=1,5,10`）；见 `yx_ablation/docs/PIPELINE.md` §6.1。

### 3.4 RQ5：视觉消融

**单条 A6**

| 模块 | 样本 | 正常 vs 乱序图 | same_parsed | 观察 |
|------|------|----------------|-------------|------|
| B2 | index=2, wrong=500 | 输出不同 | **False** | 换图后 colour/drill 预测改变 |
| B3 | index=0, wrong bug=500/fine=1500 | 输出相同 | **True** | 正常图已错（25px vs 金标 20px），换图不变 |

产物：`vision_ablation_b2_slot2.txt`、`vision_ablation_b3_slot3.txt`

**批量 B4**（`vision_ablation_batch_summary.json`）

- 10 个 index：`0,2,5,10,20,50,100,150,200,300`
- 错图偏移：`wrong_offset=+500`

| 模块 | same_parsed 率 | 解读 |
|------|----------------|------|
| **B2** | **0%**（10/10 换图后解析变） | 定位模块强依赖双图 |
| **B3** | **80%**（仅 index 10、100 变） | 多数样本换无关图输出不变，可能部分依赖 CSS 片段 |

**B4b 无 HTML 仅双图**（`vision_ablation_b3_images_only_summary.json`，`prompt_mode=images_only`）

| 模块 | same_parsed 率 | 对比 B4（含 CSS） |
|------|----------------|-------------------|
| **B3** | **20%**（2/10 变） | 80% → 20%，去掉片段后视觉依赖显著上升 |

说明 B3 **同时依赖双图与 CSS 片段**：有片段时模型可「读代码」；仅双图时仍有一定视觉响应，但不足以支撑生产级 strict。

B4 首次失败原因：`vision_ablation_batch.py` 路径算错（`parents[2]`→`/root`）；已修复为 `parents[1]`（`/root/yzy`）后重跑通过。

### 3.5 RQ1 / L2：Qwen API 与系统 Pipeline（`yx`，未跑通）

以下实验全部走 **`yx/` 架构**（`VisualFixPipeline`、`PlaywrightRenderEngine`、`yx/cases/`、`yx/backend/.env`），**当前一律未跑通，禁止实施**：

| 计划任务 | 脚本位置 | 状态 |
|----------|----------|------|
| A1 API 端到端 | `yzy/scripts/batch_api_eval.py` → import `yx.backend` | **blocked** |
| A2 API 全 Pipeline | 同上 | **blocked** |
| C2 Fix Rate@K | `yx/scripts/batch_pipeline_eval.py` | **blocked** |
| C3 方案 A vs Pipeline | 同上 | **blocked** |
| C4 RQ1 终稿对比 | `yzy/scripts/ablation_rq1_final.py` | **blocked** |

目录中或存在的 `rq1_qwen_api_end2end.json`、`rq1_qwen_api_pipeline.json`、`rq1_pipeline_vs_api_final.json` 为早期试探输出，**不得写入课程报告正式结论**。待 `yx` Pipeline 端到端验证通过后再重跑整条 Track A（yx）+ Track C。

**RQ1 现阶段可写内容**：仅引用 **L1** 零样本 strict（4–7%）与方案 A 离线结论（strict=0）；Fix Rate / API 对比留空或标「待系统联调」。

### 3.6 补跑消融解读（2026-06-12，5090）

| 实验 | 结果 | 对论文的意义 |
|------|------|--------------|
| A5 文本 n=200 | 2.5% | **差但有利**：证明 B3 必须用 VLM+视觉，不能退化为纯文本 |
| B3 + defect-type n=200 | 56% | **支持生产决策**：不加 type（57.5%）更好或持平，线上去掉 type 合理 |
| B3 + candidates prompt | 52% | **支持训练设计**：candidates 应用于解码约束，写入 prompt 反而降分 |
| B3 无 property 约束 | 57.5% | **约束无害**：`constrain_property` 不拉低 strict，且符合训练假设 |
| B4b 仅双图 | same_parsed 20% | **模态互补**：双图+片段缺一不可 |
| FR-L1 case-id | 联合 10.5% | **方法局限**：键覆盖不足，不作主结论；index 19.5% 仍为主数字 |

---

## 4. 按研究问题（RQ）归纳

| RQ | 问题 | 已完成证据 | 结论摘要 |
|----|------|------------|----------|
| **RQ1** | 相对 Qwen API + Pixelmatch | L1 零样本 + 方案 A 离线 | **`yx` API/Fix Rate 未跑通，勿写** |
| **RQ2** | 方案 A vs 方案 B Pipeline | 方案 A strict=0（`yzy` 离线） | **`yx` C3 未跑通** |
| **RQ3** | 微调 vs 零样本/纯文本/API | A4/A5/B1/B2/D1–D3/B1b/B2b | 微调 **6–15×** 零样本；QLoRA **>** API；文本 **2.5%** |
| **RQ4** | 闭环 K=5 vs 开环 K=1 | FR-L1 联合 **19.5%** + L2 Fix Rate@K（**对照联合基准 ~66% @K=5**，非独立乘积 ~77%） | case-id 10.5% 仅脚注 |
| **RQ5** | 色块定位 vs 猜 HTML | A6 + B4/B4b + B3 prompt 对照 | B2 强依赖视觉；B3 需 **双图+CSS**；生产 prompt 最优 |

---

## 5. 产物路径索引

```
/root/autodl-tmp/yzy/outputs/ablation_study/
├── run_checkpoint.json              # 任务状态机
├── rq3_zeroshot_vs_finetuned.json   # RQ3 汇总（16 条）
├── joint_strict_case_id.json        # FR-L1 case-id 配对（联合 10.5%）
├── ablation_study_20260612.tar.gz   # 2026-06-12 打包
├── figures/                         # 自动出图（9 张）
├── vision_ablation_b3_images_only_summary.json
├── b2_b3_pairing_report.json
├── joint_strict_vs_independent.json # FR-L1 联合 strict
├── vision_ablation_batch_summary.json
├── fix_rate_theory_table.json
├── rq1_qwen_api_*.json            # yx 试探产物，结论不可用
├── vision_ablation_b2_slot2.txt     # A6 B2
├── vision_ablation_b3_slot3.txt     # A6 B3
└── tasks/
    ├── A4_zeroshot_b2_vlm/summary.json
    ├── A4_zeroshot_b3_vlm/summary.json
    ├── A5_b3_text_zeroshot_50/summary.json
    ├── B1_b2_stratified/summary.json
    ├── B2_b3_stratified/summary.json
    ├── B1b_b2_validation/summary.json
    ├── B2b_b3_validation/summary.json
    ├── B3_prompt_with_type/summary.json
    ├── A5_b3_text_zeroshot_200/summary.json
    ├── B3_prompt_with_type_200/summary.json
    ├── B3_A3_prompt_candidates/summary.json
    ├── B3_A4_no_constrain_property/summary.json
    └── FR_L1_joint_strict/run.log
```

课程报告对应章节：`yzy/docs/course_report/main.tex` → `\section{消融实验}`（`sec:ablation_rq`）。

---

## 6. 复现命令（5090）

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate yzy_lora
cd /root/yzy

# 全量调度（断点续跑）
python scripts/ablation_runner.py --manifest scripts/ablation_manifest.yaml

# 单独重跑示例
python scripts/ablation_rq3_summary.py \
  --out-root /root/autodl-tmp/yzy/outputs/ablation_study

python scripts/vision_ablation_batch.py \
  --out /root/autodl-tmp/yzy/outputs/ablation_study/vision_ablation_batch_summary.json

python scripts/pipeline_joint_strict.py \
  --b2-adapter /root/autodl-tmp/yzy/finetuned_models/slot_2/lora_adapter \
  --b3-adapter /root/autodl-tmp/yzy/finetuned_models/slot_3/lora_adapter \
  --glob-b2 '/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet' \
  --glob-b3 '/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet' \
  --pair-mode index --max-samples 200 \
  --out /root/autodl-tmp/yzy/outputs/ablation_study/joint_strict_vs_independent.json
```

> **禁止**：在 `yx` 跑通之前，不要执行 `queue_api_eval.sh`、`batch_api_eval.py`、`batch_pipeline_eval.py` 及任何写入 `yx/cases/` 的导出。

---

## 7. 未完成项与后续

| 项目 | 代码库 | 状态 |
|------|--------|------|
| A1/A2 Qwen API 评测 | `yx` + `yzy/scripts/batch_api_eval.py` | **禁止启动** |
| C2/C3/C4 L2 Fix Rate | `yx` | **禁止启动** |
| `yx` Pipeline 端到端联调 | `yx/backend` | 前置条件；未完成前不做任何 L2 消融 |
| ~~A5 n=200 / B3 补跑等~~ | `yzy` | **2026-06-12 已完成**（`queue_yzy_pending_ablations.sh`） |
| 消融图表 + bundle | `yzy` | **已完成**（9 图 + `ablation_study_20260612.tar.gz`） |

### 7.1 代码变更摘要（2026-06-11 补丁 + 2026-06-12 跑通）

- `parquet_b3_repair.py`：新增 `images_only`、`with_candidates` prompt 模式
- `analyze_b3_errors.py`：修复 `with_type` 未传入 `defect_type`；支持新 prompt 模式
- `pipeline_joint_strict.py`：新增 `--pair-mode case_id`
- `vision_ablation_batch.py`：`--b3-prompt-mode images_only`
- `ablation_manifest.yaml`：登记 D1–D3 以外的新增待跑任务

---

## 8. 一句话结论

**可信 `yzy` L1 结论：QLoRA 41%/57.5%（val）、60%（test），优于 API 与零样本；生产 B3 prompt（57.5%）经 n=200 对照优于 defect-type/candidates；双图+CSS 互补（B4b 20% vs B4 80%）；联合 strict 主数字 **19.5%**（index）。L2 Fix Rate@K 以 **联合基准**（非 45%×57% 独立乘积）对照；`yx_ablation` C2 n=200 批跑进行中。**

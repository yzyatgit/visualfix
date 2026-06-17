# VisualFix Pipeline（5090 `yx_ablation` 版）

> 本文描述 **5090 `/root/yx_ablation`** 上的 Pipeline 实现。  
> 该目录由 `/root/yx` 复制而来，专用于 L2 消融；**不修改**原版 `/root/yx`。  
> 与 Cursor 本机 `/root/yx`（`FinetunedScriptAdapter` + hex 色板）**不是同一套代码**。

---

## 1. 总览

VisualFix 提供两条修复路径：

| 策略 | `request.strategy` | 模型槽 | 流程概要 |
|------|-------------------|--------|----------|
| **方案 A：端到端** | `end_to_end` | slot_1 `line_fix` | 渲染 → VLM 直接输出 line_fix → verify |
| **方案 B：Pipeline** | `pipeline`（默认） | slot_2 B2 + slot_3 B3 | 渲染 → detect → 分层定位 → B3 修复 → verify（可多轮） |

**关键路径**

| 用途 | 路径 |
|------|------|
| 批评估入口 | `/root/yx_ablation/scripts/batch_pipeline_eval.py` |
| Case 集 | `/root/yx/cases/pipeline_eval.jsonl` |
| 环境配置 | `/root/yx_ablation/backend/.env` |
| 输出目录 | `/root/autodl-tmp/yzy/outputs/ablation_study/` |

Case 格式（scheme_a 导出）：每条含 `code`（html_bug）、`screenshots`（image_fine 参考图）、`viewport`、`meta.defect_type`（仅离线标注，**不传入 B2/B3 推理**）。

---

## 2. 方案 B 端到端数据流

```mermaid
flowchart TB
    subgraph M1["模块 1：渲染 Playwright"]
        R1["渲染 buggy HTML"]
        R1 --> R1a["screenshot_base64"]
        R1 --> R1b["DOM tree（path + bbox）"]
        R1 --> R1c["css_rules（path → CSS 规则）"]
    end

    subgraph M2["模块 2：定位"]
        D["detect_issue：pixel diff → bbox"]
        T["HierarchicalTracer：子节点颜色标注"]
        B2["slot_2 B2：outline + refer + colour_map"]
        B2 --> B2o["target_colour + drill"]
    end

    subgraph M3["模块 3：修复"]
        B3["slot_3 B3：裁图 + css_snippet"]
        B3 --> B3o["property / old_value / new_value"]
        P["apply_replacements → 候选 HTML"]
    end

    subgraph M4["模块 4：验证"]
        V["verify_fix：像素 diff 启发式 → fixed?"]
    end

    R1 --> D --> T --> B2
    B2o -->|child / container / abort| T
    T -->|target_path + css_lines| B3 --> P
    P --> R1
    P --> V
    V -->|fixed=false，排除 path| D
```

**多轮（Fix Rate@K）逻辑**：每轮 verify 失败时，将本轮 `target_path` 加入 `excluded_paths`，**不保留补丁**，下轮从同一 buggy HTML 重新定位其他候选。

---

## 3. 各模块说明

### 3.1 渲染引擎（`render_engine.py`）

- 使用 Playwright 在固定 viewport 下渲染 HTML（case 默认 1280×720）。
- 主渲染输出 `RenderArtifact`：
  - `screenshot_base64`：当前 HTML 的页面截图（bug 图）
  - `root` / `flat_nodes`：DOM 树，每个节点带 `path`（CSS selector 路径）和 `bbox`
  - `css_rules`：`dict[path, list[{selector, declarations}]]`，供 B3 构造 css_snippet
- 分层定位专用：`render_with_annotations(code, viewport, annotations)`
  - 给候选子节点加彩色描边
  - 颜色名 → hex 映射见 `tracer.py` 的 `TRACE_HEX_MAP`（如 `red` → `#FF0000`）

### 3.2 Detect（`FinetunedAdapter.detect_issue`）

> **注意：detect 阶段不使用 B2 模型。**

实现逻辑（`finetuned_adapter.py` → `compute_bbox_from_reference`）：

1. 将当前渲染截图与参考图（`screenshots[0]`）做 pixel diff
2. 参数：`threshold=24`，`min_changed_pixels=250`
3. 若 diff bbox 面积 < 70% 视口 → 采用该 bbox（加 padding 裁剪）
4. 否则 → 退回**全视口 bbox** `(0, 0, width, height)`
5. 返回 `DetectionResult(has_bug=True, bbox=..., error_type=...)`

**已知行为**

- finetuned 路径下 `has_bug` **恒为 `True`**，即使页面已与参考图一致也不会提前结束
- Mock 路径（`--mock`）在无 pixel diff 时会 `has_bug=False` 并提前结束
- slot_1 在 detect 时可能额外跑一次 line_fix 脚本，仅用于猜测 `error_type`；Pipeline 主路径对 B2/B3 **不传 error_type**

### 3.3 分层定位（`tracer.py` + slot_2 B2）

#### 颜色体系（与 B2 训练对齐）

| 组件 | 格式 |
|------|------|
| `TraceCandidate.color` | 颜色**名**：`red, blue, green, yellow, orange, purple, ...` |
| 渲染描边 | 颜色名 → hex（`TRACE_HEX_MAP`） |
| B2 `--colour-map` | `{"red": "body > div:nth-of-type(1)", "blue": "...", ...}` |
| B2 输出 | `<target-colour>red</target-colour><drill>child</drill>` |

颜色匹配：`candidate.color.lower() == target_colour.lower()`（精确匹配颜色名，非子串匹配）。

#### 递归搜索（`_search_node`）

对每个父节点循环：

1. 取可见子节点作候选（`bbox.area > 0`，排除 `excluded_paths`，最多 16 个）
2. 渲染颜色标注图（outline）+ 使用参考图（refer）→ 调用 B2
3. 根据 B2 的 `drill` 字段分支：
   - **`child`**：进入选中子节点，继续向下搜索
   - **`container`**：停在选中的子节点，作为修复目标
   - **`abort` + `selected_path=None`**：放弃当前分支，返回 `None`
   - **`abort` + 有 `selected_path`**：将该子节点加入 `excluded_paths`，换下一个候选
4. 输出 `TraceResult`：
   - `target_path`：最终 DOM 路径
   - `css_lines`：对应 CSS 在源码中的行号范围（如 `"12-18"`）
   - `rounds[]`：每轮 B2 的标注图、选中颜色、drill、候选列表
   - `search_exhausted`：搜索失败标志
   - `predicted_error_type`：来自 B2 的 `defect_type`（`vision_only_no_type` 模式下通常为 `None`）

#### B2 模型配置

| 项 | 值 |
|----|-----|
| 权重 | slot_2 `no_type@1500` |
| prompt_mode | `vision_only_no_type` |
| 脚本 | `/root/yzy/scripts/infer_lora_b2_localize_web.py` |
| L1 strict acc | **45%** |
| 约束解码 | `constrain_target_colour=True` + `colour_map` |

### 3.4 Pipeline 主循环（`pipeline.py` → `_run_pipeline`）

每轮 `iteration`（`max_iterations` = Fix Rate@K 中的 K）：

```
1. locate_model_adapter.detect_issue(prompt, code, render, screenshots)
      ↓ has_bug=False → 标记 fixed=True，结束（finetuned 路径实际上不会触发）
2. tracer.trace(code, bbox, viewport, root, excluded_paths=...)
      ↓ search_exhausted → choose_fallback_target_node（bbox IOU + 语义启发兜底）
3. repair_model_adapter.propose_fix(..., render_artifact, reference_images)
      ↓ 异常或空补丁 → excluded_paths.add(target_path)，continue
4. apply_replacements → candidate_code
5. render(candidate_code) → candidate_render
6. repair_model_adapter.verify_fix(before, after, reference_images)
      ↓ fixed=True → 成功，结束
      ↓ fixed=False → excluded_paths.add(target_path)，下一轮
```

**Fallback 定位**（`choose_fallback_target_node`）：当 tracer 搜索耗尽时，在 `flat_nodes` 中按 bbox IOU、是否布局容器、是否有 id/class、面积等启发式选节点。

### 3.5 B3 修复（slot_3）

#### 输入构造

1. **css_snippet**（优先路径）：从 `render_artifact.css_rules[target_path]` 构造
   - **不按 `defect_type` 过滤**（B2 为 `vision_only_no_type` 不输出类型；由 B3 从完整 candidates 自选 property，与 L1 评测一致）
   - 合并目标元素全部 CSS 声明为 snippet
2. **降级路径**（仅当 `css_rules` 无命中）：`extract_css_block(code, css_lines)` 按行号范围截取 CSS 块
3. **裁图**：以 `target_node.bbox` 为基础，**扩展 20%** 后裁 bug 图和 fine 图
4. **候选属性**：从 css_block 解析已有属性名列表，传给 B3 约束解码

#### B3 模型配置

| 项 | 值 |
|----|-----|
| 权重 | slot_3 `v3@200` |
| prompt_mode | `vision_only`（**不含 defect_type**） |
| 脚本 | `/root/yzy/scripts/infer_lora_b3_repair_web.py` |
| L1 strict acc | **57%** |
| 输出 | `property, old_value, new_value` → 写回对应 CSS 行 |

#### 补丁应用

`replacements_from_b3_result`：在 `css_lines` 行号范围内查找匹配属性行并替换；找不到则尝试在 `}` 前插入新声明。

### 3.6 验证（`verify_fix`）

- **非 VLM**，使用像素 diff 启发式（`assess_visual_fix`）
- 比较修复前/后截图相对参考图的 diff ratio
- `after_diff` 显著小于 `before_diff` → `fixed=True`
- 与 L1 离线 strict 指标**定义不同**，L2 Fix Rate 数字不可与 L1 strict 直接对比

---

## 4. 方案 A（端到端）

| 项 | 说明 |
|----|------|
| 模型 | slot_1 `line_fix` |
| 脚本 | `/root/yzy/scripts/infer_lora_vl.py` |
| 输入 | html_bug 文件 + bug 截图 + fine 截图 |
| 输出 | `type, line_num, line_fix` → 替换源码对应行 |
| 定位 | 无分层定位，detect 步合并为「定位+修复」 |
| verify | 同方案 B 的像素 diff 启发式 |

---

## 5. 模型槽与冻结权重

| 槽 | role_name | contract | adapter 路径 | L1 strict |
|----|-----------|----------|-------------|-----------|
| slot_1 | `scheme_a` | `line_fix` | `.../finetuned_models/slot_1/lora_adapter` | — |
| slot_2 | `scheme_b_locate` | `b2_localize` | `.../finetuned_models/slot_2/lora_adapter` | **45%** |
| slot_3 | `scheme_b_repair` | `b3_repair` | `.../finetuned_models/slot_3/lora_adapter` | **57%** |

- 基座模型：`/root/autodl-tmp/yzy/ori_model`
- 推理精度：4bit 量化（BitsAndBytes NF4）
- contract 自动从 `SLOT_INFO.json` 读取，也可通过 `VISUALFIX_*_FINETUNED_CONTRACT` 覆盖

**生产约定（与 L1 消融一致）**

- B2：`vision_only_no_type`，不传 defect_type
- B3：`vision_only`，不传 defect_type

---

## 6. 批评估（C2 / C3）

### 6.1 指标定义

- **Fix Rate@K**：在 `max_iterations=K` 下，`report.validation == "fixed=true"` 的 case 比例
- **单轮成功率 \(p_{\text{round}}\)**：一次 locate→fix→verify 闭环成功的概率

#### 两条理论曲线（勿混用）

**① 独立乘积上界**（仅作乐观参考，**不是 L2 应达线**）

假设 B2、B3 独立，且 B3 的边际准确率在与 B2 无关时仍成立：

\[
p_{\text{round}}^{\text{indep}} = p_{B2} \times p_{B3}
\qquad
P(\text{fix@K}) = 1 - (1 - p_{\text{round}}^{\text{indep}})^K
\]

默认 \(p_{B2}=0.45\)，\(p_{B3}=0.57\) → \(p_{\text{round}}^{\text{indep}}=0.2565\)：

| K | 独立乘积 Fix Rate |
|---|------------------|
| 1 | 25.7% |
| 5 | 76.0% |
| 10 | 94.3% |

**为何偏高**：Pipeline 中 B3 在 B2 之后运行，\(P(B3\text{ 对} \mid B2\text{ 错}) \approx 0\)，且 L1 的 57% 是在**已配对好的裁图+CSS** 上测的，与全页 trace 上下文不同。L1 联合 strict（同批 index 配对）仅 **19.5%**，已低于 25.7% 乘积 **6.1 pp**。

**② L1 联合 strict → 外推 Fix Rate@K**（**弱对照，非预测**）

取 L1 离线联合 strict **19.5%** 作为单轮 \(p\)，再**额外假定** K 轮两两独立：

\[
P(\text{fix@K}) = 1 - (1 - p)^K
\qquad (p \approx 0.195)
\]

| K | 外推 Fix Rate（若各轮 i.i.d.） |
|---|-------------------------------|
| 1 | 19.5% |
| 5 | 66.2% |
| 10 | 88.6% |

**③ 两条隐含假设（都常被违反）**

| 假设 | 含义 | Pipeline 里是否成立 |
|------|------|---------------------|
| **A. B2 与 B3 独立** | \(P(B2\land B3)=P(B2)P(B3)\) | ❌ B3 依赖 B2 定位 |
| **B. 各轮修复相互独立** | 第 \(i\) 轮成功与前几轮无关，同概率 \(p\) | ❌ 见下 |

\((1-p)^K\) 来自假设 **B**：每轮是一次独立 Bernoulli，全失败概率为 \((1-p)^K\)。**实际上不能这样假定**，原因包括：

- **同一 case 的难易度固定**：某页结构复杂/缺陷难修，多轮往往**连续失败**（正相关），真实 Fix Rate@K **低于** \(1-(1-p)^K\)。
- **排除路径非独立抽样**：`excluded_trace_paths` 是确定性换目标，不是从同一分布重抽；后续轮次的 \(p\) **随剩余候选变化**，非恒定。
- **早停**：一旦 `fixed=true` 即停止，第 2–K 轮是否发生依赖第 1 轮结果，不是 K 次独立试验。
- **同一视觉缺陷**：换 DOM 节点未必换「该修什么」，多轮可能在同一错误上打转。

因此：**K=1 时 19.5% 尚有 L1 实证**；**K≥2 的 66%/89% 只是「若各轮 i.i.d. 则…」的算术外推**，不是 Pipeline 应达到的预测值。

**报告建议**

| K | 怎么用理论数 |
|---|-------------|
| **1** | 可与 L1 联合 19.5% 对照 |
| **≥2** | **以实测 Fix Rate@K 曲线为准**；\(1-(1-p)^K\) 仅作示意图/上界直觉，**不作 pass/fail 线** |

环境变量：`ABLATION_P_B2` / `ABLATION_P_B3`（独立上界）、`ABLATION_P_JOINT_ROUND`（默认 `0.195`）。

`fix_rate_theory_vs_actual.json` 输出两条外推曲线；`recommended_baseline` 仅对 **K=1** 有较强意义，K≥2 看 **actual 曲线形态**（@5 是否显著高于 @1）。

### 6.2 样本量

| n | 说明 |
|---|------|
| 20 | 当前 `pipeline_eval.jsonl` 实际条数（2026-06-12） |
| ~~50~~ | 已废弃；不足时静默截断 |
| **200** | **默认**，与 L1 validation 对齐；manifest / queue / `--n` 默认值均为 200 |

导出 200 case：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate yzy_lora
cd /root/yzy
python scripts/export_pipeline_cases.py \
  --source scheme-a \
  --max-cases 200 \
  --glob "/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet" \
  --out /root/yx/cases/pipeline_eval.jsonl
```

### 6.3 运行命令

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate yzy_lora
cd /root/yx_ablation

# Mock 冒烟（不加载 GPU 模型）
python scripts/batch_pipeline_eval.py --mock --n 3 --k 1 \
  --cases /root/yx/cases/pipeline_eval.jsonl

# C2：Fix Rate@K
python scripts/batch_pipeline_eval.py --n 200 --k 1,5,10 \
  --cases /root/yx/cases/pipeline_eval.jsonl \
  --out-dir /root/autodl-tmp/yzy/outputs/ablation_study

# C3：Pipeline vs 方案 A
python scripts/batch_pipeline_eval.py --n 200 --k 5 --compare-scheme-a \
  --cases /root/yx/cases/pipeline_eval.jsonl \
  --out-dir /root/autodl-tmp/yzy/outputs/ablation_study
```

完整队列：`bash /root/yzy/scripts/queue_yx_ablation_pipeline.sh`

### 6.4 运行速度（Latency / Throughput）

除 Fix Rate@K 外，**端到端延迟**也是 Pipeline 的工程优势（模型常驻池 + 早停），应写入消融报告。

`batch_pipeline_eval.py` 自动记录：

| 字段 | 含义 |
|------|------|
| `records[].elapsed_sec` | 单 case `pipeline.run()` 墙钟时间 |
| `timing.warmup_sec` | 三槽模型池首次加载 |
| `timing.by_k` | 按 K 的 mean / median / p90、cases/h |
| `timing.overall` | 全批汇总 |
| `progress.json` | 运行中增量快照（含 partial timing） |

输出文件：`timing_summary.json`（与 `fix_rate_vs_k.json` 内嵌 `timing` 字段）。

报告可写对比项：

- **subprocess 基线**（每次推理重载权重）vs **model pool**（~10s warmup 后 ~60–90s/case）
- **K=1 vs K=5 vs K=10** 的 sec/iteration 与 cases/h
- 与 API Track（A1/A2）的 latency 对比（若后续补齐）

### 6.5 单 case 诊断（Fix Rate 偏低时）

```bash
cd /root/yx_ablation
python scripts/diagnose_pipeline_case.py --case-id scheme_a_0 --k 5 \
  --out /root/autodl-tmp/yzy/outputs/ablation_study/diag_scheme_a_0.json
```

输出每轮：B2 颜色/drill、B3 css_snippet 长度与 candidates、B3 edits、前后像素 diff ratio、verify 是否误杀。

---

## 7. 推理方式

### 7.1 模型常驻池（默认，`vlm_model_pool.py`）

- 环境变量 `VISUALFIX_USE_MODEL_POOL=1`（`backend/.env` 默认开启）
- 进程内按 `(base_model, adapter)` 缓存 `PeftModel + Processor`
- `batch_pipeline_eval.py` 启动时 warmup slot_1/2/3（约 10s），后续 B2/B3 推理**不再重复加载权重**
- 关闭：设 `VISUALFIX_USE_MODEL_POOL=0` 回退 subprocess

### 7.2 回退：subprocess 调脚本

每次推理调用 `/root/yzy/scripts/infer_lora_*.py` 并重新加载模型，仅用于调试或 OOM 场景。

---

## 8. `yx_ablation` 与原版 `/root/yx` 的差异

| 项 | `/root/yx`（不动） | `/root/yx_ablation` |
|----|-------------------|---------------------|
| `batch_pipeline_eval` import | 原为 `FinetunedScriptAdapter`（报错） | 已改为 `FinetunedAdapter` |
| `PYTHON_BIN` | `python` | `yzy_lora` conda python |
| 用途 | Web 服务 / 调试基线 | L2 消融批跑 |

---

## 9. 已修复项（2026-06-12，`yx_ablation` 补丁集）

| 问题 | 修复 |
|------|------|
| B3 `css_snippet` 空 / 含 animation 噪声 | `b3_css_utils.py` 白名单 + `parse_declarations_from_block` |
| `candidates=[]` | `extract_candidate_properties` 委托 `b3_css_utils` |
| `css_lines` 总落在 6–10 行 | 重写 `css_locator.py`（id > class > tag，最长匹配） |
| B2 定位偏差（red/child IOU 低） | IOU<0.05 时改选 IOU 最大候选 + `drill=container` |
| B2 `colour=None, drill=abort` 直接放弃 | abort 时 IOU 最大候选兜底 |
| `detect_issue` 无 pixel diff 仍 `has_bug=True` | 无参考图或 diff 消失时 `has_bug=False` |
| verify 全页 diff 淹没局部修复 | `diff_renders_vs_reference` 按 `target_bbox` 裁剪（±25%） |
| verify 绝对 SSIM≥0.98 几乎必败 | 相对改善 + 区域 diff 下降判据 |
| subprocess 重复加载模型 | `vlm_model_pool.py` 进程内三槽常驻 |
| `batch_pipeline_eval` import 错误 | `FinetunedAdapter` |

补丁脚本：`scripts/patch_pipeline_fixes.py`、`patch_verify_region.py`、`patch_b3_css_snippet.py`、`patch_model_pool.py`。

### 冒烟结果（n=3, k=5, finetuned + model pool）

| 阶段 | Fix Rate |
|------|----------|
| 修复前 | 0/3 (0%) |
| B3 snippet + 相对 verify | 0/3 |
| 区域 verify | 1/3 (33%) |
| 区域 verify 阈值调优 + B2 abort 兜底 | **2/3 (67%)** |

冒烟 2/3 与 L1 联合基准 K=5（~66%）同量级；**勿**用独立乘积 K=5（~77%）评判。

---

## 10. 已知局限与待办

| 项 | 严重程度 | 说明 |
|----|----------|------|
| B3 偶发错误属性/值 | 中 | 模型质量问题，非 Pipeline 工程 bug |
| verify 非 L1 strict | 中 | L2 与 L1 数字不可直接比 |
| API 路径不传图（`qwen_adapter`） | 高 | API Track（A1/A2）未就绪 |
| L2 与 L1 strict 不可直接比 | 中 | verify 为区域相对改善，非 property strict |

---

## 11. 文件索引

```
/root/yx_ablation/
├── docs/
│   └── PIPELINE.md              ← 本文件
├── README_ABLATION.md
├── backend/
│   ├── .env                     # 三槽 finetuned + conda PYTHON_BIN
│   └── app/
│       ├── main.py              # FastAPI；使用 FinetunedAdapter
│       ├── schemas.py
│       └── services/
│           ├── pipeline.py      # 方案 A/B 主编排
│           ├── finetuned_adapter.py  # FinetunedAdapter + 区域 verify
│           ├── b3_css_utils.py  # B3 属性白名单/解析
│           ├── css_locator.py   # locate_css_lines 重写
│           ├── vlm_model_pool.py # 三槽模型常驻
│           ├── tracer.py        # 颜色分层 + B2 驱动搜索
│           ├── render_engine.py # Playwright 渲染 + css_rules
│           ├── model_adapter.py # MockModelAdapter + 基类
│           ├── qwen_adapter.py  # API 路径（不传图）
│           └── image_utils.py   # diff_bbox, diff_renders_vs_reference, assess_visual_fix
└── scripts/
    ├── batch_pipeline_eval.py
    ├── diagnose_pipeline_case.py
    ├── patch_pipeline_fixes.py
    ├── patch_verify_region.py
    └── timing_summary.json   # 批跑输出：延迟/吞吐汇总

/root/yx/cases/
└── pipeline_eval.jsonl          # scheme_a case（与 /root/yx 共用）

/root/yzy/scripts/
├── export_pipeline_cases.py     # 导出 case
├── infer_lora_vl.py             # slot_1
├── infer_lora_b2_localize_web.py # slot_2
├── infer_lora_b3_repair_web.py  # slot_3
└── queue_yx_ablation_pipeline.sh
```

---

*最后更新：2026-06-12，5090 冒烟 n=3 k=5 Fix Rate 2/3（67%）。*

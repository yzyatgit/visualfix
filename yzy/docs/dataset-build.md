# VisualFix 数据集构建文档

## 1. 概述

VisualFix 是一个面向网页 CSS 视觉缺陷的自动检测与修复系统，其核心训练依赖无法从现有公开数据集中直接获取：现有的 HTML/截图配对数据集（如 WebSight、WebCode2M）均不包含缺陷标注，且无法找到同时满足"层级定位"与"属性修复"两种不同任务格式需求的数据集。因此，本项目构建了两个专用训练集。

本文档描述上述两个数据集的完整构建过程，包括历代方案的设计思路与淘汰原因，以及最终方案的详细规格。两个数据集分别为：

- **dataset-b2**：服务于 Stage 2 层级定位模型，训练模型在带有颜色编码 outline 的截图中定位目标缺陷元素；
- **dataset-b3**：服务于 Stage 3 CSS 修复模型，训练模型根据元素级裁剪截图和 CSS 上下文片段，输出属性级修复指令。

两者的任务建模、数据来源、字段设计和构建流程完全独立。

---

## 2. 数据来源

**WebCode2M**（`xcodemind/webcode2m_purified`）是本项目的主要 HTML 来源，包含约 256 万条真实网页样本，每条记录包含完整 HTML/CSS 源码、渲染截图及 DOM 元素坐标信息。相较于 WebSight 等合成数据集，真实网页具有更复杂的 CSS 嵌套结构，注入单一属性级缺陷后能产生可感知的视觉变化，是构建视觉缺陷数据集的更合适来源。

dataset-b2 的构建以 **dataset-ori**（二代方案产物）作为输入，详见第 3.2 节。

dataset-b3 的构建使用了从 WebCode2M 中预下载并过滤的数据子集，包含约 200000 条 HTML 样本，用于规避流式下载的延迟损耗。

---

## 3. 方案演进与淘汰原因

本项目在最终方案确定前经历了三轮迭代。以下按时间顺序记录各代方案的设计思路与淘汰原因。

### 3.1 1代方案（WebSight + extract/inject）

**方案描述**

以 HuggingFace WebSight v0.1（82.3 万行，71 个 Parquet 分片，纯合成 Tailwind CSS 页面）为数据来源，设计了两个独立模块：`extract` 负责从原始分片中读取 HTML 和截图并输出中间文件，`inject` 负责对 HTML 注入 CSS 缺陷并使用 Playwright 重新渲染，最终生成目标数据集。目标规模为 50000 条样本。

产出的数据集格式如下：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | 样本唯一标识 |
| `code` | string | 原始 HTML（含 CSS） |
| `image` | binary | 原始页面截图 |
| `bug_code` | string | 注入缺陷后的 HTML |
| `bug_image` | binary | 缺陷页面截图 |
| `bug_type` | string | 缺陷类型标签 |

缺陷注入通过正则表达式直接替换 `<style>` 标签内的 CSS 文本实现，覆盖布局错位、样式异常、尺寸失调、层叠错误四类，但初始参数过于保守（margin/padding 倍率为 1.4×/1.6×，颜色选取近白/近黑色，z-index 偏移量仅 ±5~50）。

**淘汰原因**

该方案在实践中产出了完全不可用的数据集。根本原因在于 WebSight 的 HTML 基于 Tailwind utility class 合成，页面结构极度扁平，CSS 规则稀疏，注入参数保守时视觉变化几乎不可感知；即便修正注入参数，合成页面的视觉语义也与真实缺陷相去甚远。此外，产出 schema 不含任何结构化标注（无 selector、无属性名、无 GT），完全无法用于后续 Stage 的训练。方案同时存在无分区机制、无断点续传机制等工程缺陷。

### 3.2 2代方案（WebCode2M + 模块化build）

**方案描述**

将数据来源切换至 WebCode2M，通过 HuggingFace Datasets API 流式读取，引入断点续传机制和 train/val/test 配额分区。注入器改为极端化的参数策略（margin 系数 0.05×/8×，高饱和冲突色，size 变换幅度 ×0.1/×4，z-index 翻转为 -1/9999），显著提升了视觉可感知性。

渲染采用双页加载策略：先全页渲染 `html_fine` 获取动态高度，再以相同尺寸渲染 `html_bug`，通过 SSIM 阈值（> 0.9999）过滤无效样本。

产出的数据集格式如下：

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | string | 缺陷类型（中文标签） |
| `html_fine` | string | 原始 HTML |
| `image_fine` | binary | 原始页面全页截图 |
| `html_bug` | string | 注入缺陷后的 HTML |
| `image_bug` | binary | 缺陷页面全页截图 |

**淘汰原因**

二代方案存在两个独立的根本性问题：

第一，**与真实工作流不匹配**。注入器基于正则字符串替换，不感知 CSS 规则边界，且完全不记录注入元数据（selector、属性名、注入前后的值均丢弃）。Stage 2 的层级定位训练需要知道目标元素在 DOM 中的路径，Stage 3 的修复训练需要 `(selector, property, bug_value, fine_value)` 四元组作为 GT，这些信息只能通过 `css_diff` 反向重建，带来额外的解析损耗（多变更/零变更样本整行丢弃），使实际可用样本率显著低于理论产量。与此同时，schema 中的中文类型标签（"布局错位"等）与推理管道中的短英文名（`layout` 等）不一致，需要额外转换层。

第二，**构建效率低**。注入器通过正则操作原始文本，DPR 未显式设定，渲染采用单进程双页加载，吞吐量受限于串行的页面导航开销。

### 3.3 2.5代方案 (行替换对应方案)

**方案描述**

在二代产物基础上，通过单独编写的转换模块将其转换为面向源码行级修复的格式。转换逻辑为：对每对 `(html_fine, html_bug)`，使用 `difflib.SequenceMatcher` 对比 `<style>` 块内容（回退路径为 inline style 属性比较），提取发生变化的 CSS 行，并将其在原始 `html_bug` 字符串中的绝对行号映射出来。`html_fine` 字段在产出 schema 中被删除，模型仅凭 bug HTML 和截图推断修复。

产出 schema：

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | string | 缺陷类型标签 |
| `image_bug` | binary | 缺陷页面全页截图 |
| `image_fine` | binary | 原始页面全页截图 |
| `html_bug` | string | 缺陷 HTML 全文 |
| `line_num` | list\<int\> | 缺陷所在行号（1-indexed，列表） |
| `line_fix` | list\<string\> | 对应行的修复内容（列表） |

**淘汰原因**

数据集本身的格式和构建逻辑是可行的，淘汰原因来自训练阶段：该方案所依赖的微调假设——即模型可以通过观察全页截图定位到具体出错的 CSS 行，并生成语法合法的完整替换行——在实验中无法成立。全页截图对视觉定位负担过重，`line_fix` 的 free-form 文本生成空间过大，模型在该任务上的学习信号极为稀疏。

---

## 4. dataset-b2：Stage 2 层级定位训练集

### 4.1 设计目标

Stage 2 的任务是：给定缺陷页面截图，定位目标缺陷元素在 DOM 层级中的位置。系统采用颜色编码方案——将当前层级的所有子元素分别用不同颜色的 outline 高亮，再由模型输出目标元素对应的颜色，逐层下钻直至叶节点。

dataset-b2 的构建目标因此是：对于每条 ori 样本，沿 DOM 中从根节点到目标缺陷元素的路径，在每一层生成一条带颜色编码 outline 的截图样本，并附带对应的定位 GT。同时引入负样本，模拟模型在非缺陷容器处正确输出"此处无缺陷，停止下钻"的情形。

### 4.2 构建流程

```
dataset-ori（html_fine, html_bug 对）
        │
        ▼
  css_diff.py
  提取 target_selector 和 propagation
  （css_changes ≠ 1 则整行丢弃）
        │
        ▼
  DOMPathExtractor
  在 html_bug 页面中提取从根到目标元素的完整 DOM 路径
  （目标元素不可见则丢弃）
        │
        ▼
  OutlineRenderer.prepare_row()
  html_fine 截图缓存 + html_bug 加载到 bug_page
  （行级复用，不重复渲染）
        │
        ▼
  正样本生成：沿路径 3–4 个层级
  负样本生成：从路径旁的兄弟节点选取
        │
        ▼
  dataset-b2 parquet
```

多进程模式下，每个 worker 持有独立的 Playwright 浏览器实例（`DOMPathExtractor` 与 `OutlineRenderer` 共用同一浏览器进程），worker 直接写出 Parquet 文件（文件名含 worker id 前缀以避免冲突），主进程仅收集统计数据，无图像 IPC 开销。

### 4.3 数据格式

| 字段 | 类型 | 说明 |
|---|---|---|
| `image-refer` | binary | 参考截图（fine 页面，该层级父容器区域裁剪） |
| `image-outline` | binary | 带颜色 outline 的截图（bug 页面叠加色块） |
| `depth` | int32 | 当前层在 DOM 路径中的深度（根为 0） |
| `colour-map` | string | JSON 字符串，颜色 → 子元素 selector 的映射 |
| `parent-selector` | string | 当前层父容器的 CSS selector |
| `gt-xml` | string | 定位 GT，见下方格式 |
| `target-selector` | string | 目标子元素的 CSS selector（负样本为空字符串） |
| `propagation` | string | 缺陷传播类型：`self` / `children` / `inherited`（负样本为空字符串） |

GT-XML 格式：

```xml
<localization>
  <target-colour>#{hex}</target-colour>
  <drill>child</drill>          <!-- 或 container（叶节点）/ abort（负样本） -->
  <defect-type>layout</defect-type>
</localization>
```

### 4.4 正负样本策略

**正样本**：对每条 ori 样本，沿 DOM 路径选取 3–4 个层级生成正样本。路径长度不超过 3 层时取全部层级；超过 3 层时额外随机选取 1 个中间层。根层（depth=0）进行 1.5× 上采样，即出现两次（每次使用不同的随机颜色分配），理由是根层的视觉线索最弱，需要更多训练样本强化。

**负样本**：从路径各层的兄弟节点中生成，GT 中 `drill` 字段为 `abort`，表示该容器内无缺陷元素。负样本占比动态控制在总量的约 17.5%。

### 4.5 数据统计

| 项目 | 数据 |
|---|---|
| 输入样本数 | 55000 |
| 输出样本数 | ~100000 |
| train / validation / test 比例 | 继承 ori 分区 |

---

## 5. dataset-b3：Stage 3 CSS 修复训练集

### 5.1 设计目标

Stage 3 的任务是：给定目标元素的缺陷截图、参考截图及其 CSS 上下文片段，输出一条结构化的属性修复指令，指明应将哪个 CSS 属性从何值改为何值。

相较于行修复方案，属性级结构化 GT 将模型的生成空间约束在有限的属性名和属性值范围内，同时更有利于程序接口设计。

### 5.2 数据来源选择

dataset-b3 未复用 dataset-ori，而是从全新下载的 HTML parquet（200000 条）直接构建。

选择重新从原始 HTML 出发的原因是：将 dataset-ori 转换为 b3 格式时损耗率不可接受。损耗主要来自两处：其一，ori 的注入器不记录元数据，需通过 `css_diff` 反向重建变更记录，多变更或零变更样本整行丢弃；其二，ori 在渲染时未显式设定 DPR，坐标系与截图之间存在偏差，导致 crop_box 在 fine 和 bug 两张图上不对齐。从干净 HTML 出发，全程由 s3-builder 控制渲染参数，上述两类损耗从源头消除。

### 5.3 注入机制

s3-builder 使用 **tinycss2** 将 HTML 中的 `<style>` 标签解析为规则树，只操作顶层 `QualifiedRule`，跳过 `@media`、`@keyframes` 等 at-rules 及含伪元素或 `:has()` 的规则。

对于每条样本，注入器从 CSS 规则集中随机选取一条含有目标缺陷类型候选属性的规则，精确替换其中单个属性的值，并同步记录完整的 `InjectionRecord`：

```python
@dataclass
class InjectionRecord:
    selector:     str    # CSS-written selectorText
    prop:         str    # 被修改的属性名
    bug_value:    str    # 注入后的错误值
    fine_value:   str    # 原始正确值
    defect_type:  str    # layout / style / size / stacking
    propagation:  str    # self / children / inherited
    strategy_idx: int    # 子策略编号（0/1/2）
```

注入完成后通过重解析验证变更数量严格等于 1，不满足条件的样本直接跳过，从根本上保证了单缺陷的数据纯净性。

各缺陷类型的候选属性集（`CANDIDATE_PROPS`）如下：

| 缺陷类型 | 候选属性 |
|---|---|
| `layout` | `flex-direction`, `justify-content`, `margin`, `padding`, `gap` |
| `style` | `color`, `background-color`, `font-size` |
| `size` | `width`, `height`, `min-width`, `min-height`, `overflow` |
| `stacking` | `z-index`, `position`, `top`, `left`, `right`, `bottom` |

每种缺陷类型各有 3 个子策略（S0/S1/S2），共 12 个（类型 × 策略）格子，由均衡器统一调度（见 5.6 节）。

### 5.4 渲染与裁剪

**CSSOM mutation 单页渲染**

双页加载方案存在两次渲染环境不一致的风险：两次 `goto` 之间字体加载状态、滚动位置等页面状态可能发生变化，导致 fine 和 bug 截图的同一元素坐标产生偏差。为此，s3-builder 采用 CSSOM mutation 方案：加载 `html_fine` 后，通过 JavaScript 直接修改目标元素的 CSSOM 属性（`apply_css_mutation`）切换至缺陷状态，截取 bug 图，再调用同一函数还原，截取 fine 图。整个过程在同一 page 对象上完成，不重新加载页面。

该设计同时将每个样本的页面加载次数从 2 次降至 1 次，是 s3-builder 吞吐量提升的主要来源之一（详见第 8 节）。

**持久化 page 复用**

渲染器通过 `set_content` 而非 `goto` 在同一 page 对象上替换 HTML，避免了每个样本重新创建浏览器上下文的开销。DPR 在初始化时统一设定为 1，全程不变。

**元素级裁剪**

截图范围不是全页，而是目标元素的 union bbox（fine 状态 bbox 与 bug 状态 bbox 的并集）向外扩展 20% 后得到的 `crop_box`。这使模型的视野精确对准缺陷区域，同时保留足够的上下文边距。

完整的单行处理流程如下：

```
inject()  →  获取 InjectionRecord（html_bug 丢弃）
    │
load_html(html_fine)  →  set_content，复用持久 page
    │
get_bbox(fine_state)  →  fine 侧元素坐标
    │
apply_css_mutation(bug)  →  CSSOM 原地切换至缺陷状态
    │
remeasure_viewport()  →  size/layout 类缺陷可能改变文档高度
    │
extract_css_rules()  →  在 bug 状态下提取 CSS snippet
get_bbox(bug_state)  →  bug 侧元素坐标
    │
union_and_pad_bbox()  →  计算 crop_box（union + 20%）
    │
screenshot_crop(bug)  →  image_bug
    │
apply_css_mutation(fine)  →  还原 CSSOM
screenshot_crop(fine)  →  image_fine
    │
组装 Parquet 行
```

### 5.5 数据格式

| 字段 | 类型 | 说明 |
|---|---|---|
| `defect_type` | string | `layout` / `style` / `size` / `stacking` |
| `selector` | string | 目标元素的 CSS-written selectorText |
| `candidates` | string | JSON 数组，当前缺陷类型的候选属性名列表 |
| `css_snippet` | string | 目标元素在缺陷页面中的 CSS 规则块（≤2000 字符） |
| `image_bug` | binary | 缺陷状态下的元素级裁剪截图 |
| `image_fine` | binary | 正常状态下的元素级裁剪截图（同一 crop_box） |
| `gt_repair_xml` | string | 修复 GT，见下方格式 |
| `property` | string | 被修改的 CSS 属性名 |
| `bug_value` | string | 注入的错误值 |
| `fine_value` | string | 原始正确值 |
| `propagation` | string | `self` / `children` / `inherited` |
| `strategy_idx` | int32 | 子策略编号（0/1/2） |
| `snippet_empty` | bool | `css_snippet` 为空时为 `true`，样本仍保留 |

GT-XML 格式：

```xml
<repair>
  <property>flex-direction</property>
  <old_value>row</old_value>
  <new_value>column</new_value>
</repair>
```

`css_snippet` 字段由 `extract_css_rules` 从 CSSOM 中读取目标元素匹配的所有规则，按 cascade 顺序合并后过滤至 `CANDIDATE_PROPS`，并处理 `margin`/`padding`/`gap` 等 shorthand 属性（Chromium CSSOM 将其展开为 longhand 存储，需从 longhand 重建）。Snippet 为空时 `snippet_empty` 标记为 `true`，但样本仍然保留——模型可凭视觉信息尝试修复，`candidates` 字段同时提供属性类型约束。

### 5.6 均衡控制

dataset-b3 的构建不设总量上限，以源数据耗尽为止。为避免特定缺陷类型或子策略的样本过于集中，设计了双层均衡器（`Balancer`）。

均衡器维护一个 4（缺陷类型）× 3（子策略）= **12 个格子**的计数矩阵，对每条 HTML 的处理遵循以下调度策略：

1. 计算当前 HTML 对各缺陷类型的 CSS 属性评分，过滤出评分 > 0 的可行格子；
2. 计算 12 格的当前均值 `avg`，排除计数已超过 `avg × (1 + threshold)` 的超前格（threshold 默认 15%）；
3. 在剩余候选格中选择计数最小的格子；
4. 若所有格均超前（数据已足够均衡），退化为选最落后格，不浪费 HTML。

均衡器状态随检查点持久化，中断续跑后可完全恢复均衡状态。

### 5.7 数据统计

| 项目 | 数据 |
|---|---|
| 输入 HTML 样本数 | ~130000 |
| 总输出样本数 | *(待补充)* |
| train / validation / test | 7 : 2 : 1 |

---

## 6. 质量保障

以下质量过滤措施在两个数据集的构建中均有体现：

| 过滤条件 | 处置 | 说明 |
|---|---|---|
| `css_changes != 1`（b2 路径） | 丢弃 | 通过 `css_diff` 反向重建时，多变更或零变更样本污染标签 |
| 单变更验证失败（b3 路径） | 跳过 | tinycss2 重解析后确认变更数量严格等于 1 |
| 目标元素在缺陷/正常页面中均不可见 | 丢弃 | 元素 `display:none` 或尺寸为零，裁图无意义 |
| union bbox 退化（宽或高为 0） | 丢弃 | crop_box 退化为空，无法截图 |
| bbox 单侧为 None | 保留，用有效侧兜底 | 常见于 stacking 类缺陷元素偏移出视口 |
| `css_snippet` 为空 | **保留**，标记 `snippet_empty=true` | 模型仍可凭视觉信息推断修复 |
| DPR 不一致 | 构建时统一设 DPR=1 | 消除 fine/bug 截图之间的坐标系偏差 |
| 动画与过渡干扰 | 注入冻结 CSS（`animation-duration: 0s`） | 防止截图因动画帧时机不同而不稳定 |

---

## 7. 构建效率对比

各代方案在构建效率上的差距主要来自渲染策略和并发模型两个维度。

| 方案 | 渲染策略 | 并发模型 | 吞吐量 |
|---|---|---|---|
| 1代 | bug 单次渲染，fine 复用数据集原始截图 | 单进程 | — |
| 2代 ori-builder | 双页加载（fine + bug 各一次全页渲染） | 单进程 | 低 |
| 3代 s2-builder | 复用 ori 截图 + outline 叠加 | 多进程 worker 直写 | 中 |
| 3代 s3-builder | CSSOM mutation 单页渲染 | 多进程 spawn Pool | 高, ~50 items/s |

s2-builder 的效率提升主要来自

1. **行级截图缓存**，`html_fine` 全行仅渲染一次，沿路径多层共享缓存副本。

2. **多进程直写策略**，多进程分别操控playwright实例实现同时推进，虽然有覆盖损耗，但s2的构建过程可以产生大量样本，故可接受。

s3-builder 的吞吐量提升来自几处协同设计

1. **CSSOM mutation 将页面加载次数从 2 次降至 1 次**， 2代方案中每个样本需要完整地加载 `html_fine` 和 `html_bug` 两次，s3-builder 通过 CSSOM 原地 mutation 消除了第二次加载，同时规避了两次加载间环境状态不一致的正确性风险。

2. **持久化 page 复用消除了上下文重建开销**， 渲染器使用 `set_content` 替代 `goto` 在同一 page 对象上替换 HTML，样本间的浏览器上下文始终存活。每 500 次渲染后主动重启浏览器防止内存泄漏，但在此区间内无上下文销毁和重建的开销。

3. **spawn Pool 实现真正的多进程并行**， 每个 worker 持有独立的 Playwright 浏览器实例，绕过 Python GIL，可充分利用多核资源。`imap_unordered` 配合 `chunksize=4` 确保结果的非阻塞消费，进一步提升 CPU 利用率。worker 直接写出 Parquet，主进程无图像 IPC 开销。

同时，3代数据集构建过程中为了适配并行优化，构建数据集平台选择16C64G计算ECS，从而最大幅度加快构建速度。
</user_query>
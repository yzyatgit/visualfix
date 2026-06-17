# VisualFix

VisualFix 是一个面向单页面前端视觉缺陷修复的多模态 Debug 系统，支持两条运行链路：

- `方案 A`：端到端修复
- `方案 B`：Pipeline 修复

这次改造的目标不是训练模型，而是把已经训练好的微调模型可靠接入现有系统，让项目在服务器上真正跑起来。

## 这次改动后的真实能力边界

当前已可靠支持：

- `方案 A` 直接接入服务器上已有的 `slot_1` 微调模型
- 接入方式严格对齐 [FINETUNED_MODEL_INFERENCE.md](/C:/Users/Lenovo/Desktop/多模态大模型/FINETUNED_MODEL_INFERENCE.md) 的推理说明
- 后端不再自己“猜测”微调模型的 prompt / message 协议
- 后端改为直接调用训练仓库中的官方推理脚本：`/root/yzy/scripts/infer_lora_vl.py`

当前暂不宣称可靠支持：

- `方案 B` 的 `slot_2` / `slot_3` 本地微调接入

原因很直接：现有文档只给出了 `parquet_line_fix` 这一类“错误 HTML + bug 图 + fine 图 -> 行级修复”的推理协议，它天然对应 `方案 A`。  
`方案 B` 的 locate / repair / verify 是另一套流程，除非后续你们已经训练了明确兼容该流程的模型，并给出对应推理协议，否则不能把 `slot_1` 的脚本硬套进去。

所以现在系统的正确落地方式是：

- `方案 A`：走真实微调模型
- `方案 B`：先继续保留 `mock` 或 `api`
- `slot_2` / `slot_3`：先作为配置预留，不误接、不冒充已支持

## 已修改的关键文件

- [backend/app/main.py](/C:/Users/Lenovo/Desktop/多模态大模型/backend/app/main.py)
- [backend/app/services/finetuned_adapter.py](/C:/Users/Lenovo/Desktop/多模态大模型/backend/app/services/finetuned_adapter.py)
- [backend/app/services/pipeline.py](/C:/Users/Lenovo/Desktop/多模态大模型/backend/app/services/pipeline.py)
- [backend/app/schemas.py](/C:/Users/Lenovo/Desktop/多模态大模型/backend/app/schemas.py)
- [backend/.env.example](/C:/Users/Lenovo/Desktop/多模态大模型/backend/.env.example)

## 现在的接入原理

后端新增的 `finetuned` provider 不再在当前仓库里手写一套 LoRA 推理流程，而是直接把请求转成文档规定的输入，再调用服务器上的训练侧脚本：

```bash
python /root/yzy/scripts/infer_lora_vl.py \
  --base-model /root/autodl-tmp/yzy/ori_model \
  --adapter /root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter \
  --html-bug /tmp/buggy.html \
  --image-bug /tmp/bug.png \
  --image-fine /tmp/fine.png \
  --parse
```

其中：

- `html-bug` 来自前端当前代码
- `image-bug` 来自系统渲染出的当前页面截图
- `image-fine` 来自你在前端上传的参考图

脚本返回：

```text
type: <错误类型>
<行号>|<该行应改成的内容>
```

后端再把这个结果转换回项目自己的 patch 结构，并应用到代码中。

## 与之前版本的关键区别

之前的问题是：

- 自己拼 prompt
- 自己猜模型输入格式
- 在 `provider=finetuned` 失败时偷偷回退到 `mock`
- 方案 B 也试图直接复用这个 line-fix 模型

现在改成了：

- 方案 A 必须走文档规定的官方推理脚本
- `provider=finetuned` 时启动阶段就校验路径，不再静默降级
- 方案 B 明确禁止绑定当前这类 line-fix 微调脚本
- 模型返回的是 `行号|line_fix`，补丁应用也优先按行号而不是只按字符串替换

## 服务器目录约定

你给出的实际部署前提如下：

- 项目目录：`/root/yx`
- 训练 / 推理仓库：`/root/yzy`
- 优先机器：`4090D`
- 已有基座模型：`/root/autodl-tmp/yzy/ori_model`
- 已放好的模型：`/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter`
- 预留槽位：`slot_2`、`slot_3`

建议最终结构如下：

```text
/root/yx
/root/yzy
/root/autodl-tmp/yzy/ori_model
/root/autodl-tmp/yzy/finetuned_models/
├── slot_1/lora_adapter
├── slot_2/lora_adapter
└── slot_3/lora_adapter
```

注意：

- 这次改造依赖 `/root/yzy/scripts/infer_lora_vl.py`
- 如果服务器上没有 `/root/yzy`，方案 A 的 `finetuned` 接入不会启动成功

## 4090D 上的推荐操作流程

### 1. 上传项目代码到 `/root/yx`

把当前这份代码上传到：

```bash
/root/yx
```

### 2. 确认训练仓库存在

需要确保服务器上已有：

```bash
/root/yzy/scripts/infer_lora_vl.py
```

如果没有，就按 [FINETUNED_MODEL_INFERENCE.md](/C:/Users/Lenovo/Desktop/多模态大模型/FINETUNED_MODEL_INFERENCE.md) 的说明，把训练仓库同步到服务器。

### 3. 进入训练环境

优先复用训练时环境：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
```

因为 `infer_lora_vl.py` 依赖的 `torch`、`transformers`、`peft`、`bitsandbytes` 都应该在这个环境里。

### 4. 安装当前项目自身依赖

```bash
cd /root/yx
pip install -r backend/requirements.txt
npm install
python -m playwright install chromium
```

如果 Playwright 缺系统依赖，再执行：

```bash
python -m playwright install-deps chromium
```

### 5. 生成环境变量文件

```bash
cd /root/yx
cp backend/.env.example backend/.env
```

### 6. 只启用方案 A 的真实微调接入

把 `backend/.env` 至少配置成下面这样：

```env
VISUALFIX_PROVIDER=auto

VISUALFIX_BASE_MODEL_PATH=/root/autodl-tmp/yzy/ori_model
VISUALFIX_INFERENCE_SCRIPT_PATH=/root/yzy/scripts/infer_lora_vl.py
VISUALFIX_PYTHON_BIN=python

VISUALFIX_END_TO_END_PROVIDER=finetuned
VISUALFIX_END_TO_END_BASE_MODEL_PATH=/root/autodl-tmp/yzy/ori_model
VISUALFIX_END_TO_END_ADAPTER_PATH=/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter
VISUALFIX_END_TO_END_INFERENCE_SCRIPT_PATH=/root/yzy/scripts/infer_lora_vl.py
VISUALFIX_END_TO_END_PYTHON_BIN=python
VISUALFIX_END_TO_END_TIMEOUT=600

VISUALFIX_LOCATE_PROVIDER=mock
VISUALFIX_REPAIR_PROVIDER=mock
```

这就是当前最符合你真实要求的配置：

- `slot_1` 真正挂进 `方案 A`
- `slot_2` / `slot_3` 继续保留
- 整个项目可以完整运行
- 不会错误地把未验证兼容的模型接到 `方案 B`

## 启动方式

### 启动后端

```bash
cd /root/yx
source /root/miniconda3/etc/profile.d/conda.sh
conda activate yzy_lora
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

### 启动前端

另开一个终端：

```bash
cd /root/yx
npm run dev
```

访问：

- 前端：`http://服务器IP:5173`
- 后端健康检查：`http://服务器IP:8000/api/health`

## 如何验证是真的接上了模型

启动时如果以下任一项有问题，后端会直接报错，不再悄悄退回 mock：

- `BASE_MODEL_PATH` 不存在
- `ADAPTER_PATH` 不存在
- `adapter_config.json` 不存在
- `/root/yzy/scripts/infer_lora_vl.py` 不存在

这就是“可靠运行”最关键的改变。

启动后再访问：

```text
GET /api/health
```

如果方案 A 已接通，返回里应出现类似：

```json
{
  "ok": true,
  "service": "visualfix-backend",
  "models": {
    "scheme_a": "finetuned-script:scheme_a:/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter",
    "scheme_b_locate": "mock:scheme_b_locate",
    "scheme_b_repair": "mock:scheme_b_repair"
  }
}
```

## 前端实际使用方式

要让方案 A 真实调用微调模型，前端请求时要满足训练文档里的输入条件：

1. 选择 `方案 A`
2. 输入待修复页面代码
3. 上传至少一张参考图
4. 点击“诊断”

后端会：

1. 渲染当前代码，得到 bug 图
2. 读取你上传的参考图作为 fine 图
3. 生成临时 HTML 文件
4. 调用 `/root/yzy/scripts/infer_lora_vl.py`
5. 解析 `line_num|line_fix`
6. 应用补丁并重新渲染验证

## 关于 slot_2 / slot_3

这两个槽位目前仍然保留，但不要现在就写成：

```env
VISUALFIX_LOCATE_PROVIDER=finetuned
VISUALFIX_REPAIR_PROVIDER=finetuned
```

当前代码会直接拒绝这种配置并启动失败，因为这会制造“看起来接上了，实际上协议不兼容”的假象。

后续只有在满足下面条件时，才应该把它们真正接进方案 B：

1. 你们已经训练了明确给 `方案 B` 使用的模型
2. 已经有对应的 locate / repair 推理脚本或 Python 接口
3. 已知输入输出协议与方案 B 当前流程兼容

## 常见问题

### 1. 启动时报 `Inference script does not exist`

说明服务器上没有：

```bash
/root/yzy/scripts/infer_lora_vl.py
```

需要把训练仓库同步到服务器。

### 2. 启动时报 `Base model path does not exist`

检查：

```bash
/root/autodl-tmp/yzy/ori_model
```

是否存在。

### 3. 启动时报 `Adapter directory is missing adapter_config.json`

说明 `slot_1/lora_adapter` 目录不完整，模型权重没有按标准方式放好。

### 4. 后端能启动，但方案 A 请求超时

先检查：

- 4090D 是否真的有 GPU
- 当前是否使用 `yzy_lora` 环境
- 单独运行一次文档中的命令行推理是否正常

也就是先手动执行：

```bash
cd /root/yzy
python scripts/infer_lora_vl.py \
  --base-model /root/autodl-tmp/yzy/ori_model \
  --adapter /root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter \
  --html-bug /path/to/sample.html \
  --image-bug /path/to/bug.png \
  --image-fine /path/to/fine.png \
  --parse
```

如果这条命令本身就不通，Web 项目当然也不可能通。

### 5. 4090D 无卡能不能跑

不能可靠跑本地 4bit 微调推理。  
这种情况按文档处理：

- 换成有 GPU 的 4090D 实例，或
- 把相同配置迁移到 5090，前提是基座模型和训练仓库都同步过去

## 当前最推荐的落地顺序

1. 把本仓库上传到 `/root/yx`
2. 确认 `/root/yzy/scripts/infer_lora_vl.py` 存在
3. 在 4090D 上启用 `slot_1 -> 方案 A`
4. 保持 `方案 B` 为 `mock`
5. 先把完整项目跑通
6. 等未来有真正兼容方案 B 的模型和推理协议，再接 `slot_2` / `slot_3`

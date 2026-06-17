"""从 HTML 修复类 Parquet 流式构造训练样本（不另存 PNG，几乎不占额外盘）。"""

from __future__ import annotations

import glob
import io
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
from datasets import IterableDataset
from PIL import Image

logger = logging.getLogger(__name__)

ParquetTask = Literal["full_html", "line_fix"]

COLS_FULL_HTML = ("html_fine", "html_bug", "image_fine", "image_bug")
COLS_LINE_FIX = ("html_bug", "image_bug", "image_fine", "line_num", "line_fix", "type")

DEFAULT_USER_PROMPT = """第一幅图：有问题的页面渲染效果。第二幅图：正确参考渲染效果。
请根据错误 HTML 输出与参考渲染一致的完整正确 HTML 源码（只输出 HTML，不要其它说明文字）。

### 错误 HTML
{html_bug}
"""

# 基准修复方案输出格式（assistant 标签与推理时要求模型遵循的格式一致）
FIX_PLAN_FORMAT_DOC = """输出格式（严格遵守，不要 markdown 代码块或其它说明文字）：
type: <错误类型>
<行号>|<该行应改成的内容>
<行号>|<该行应改成的内容>

说明：
- 行号与下方「错误 HTML」按行计数，从 1 开始（第 1 行为文件第一行）。
- 多条修正时每个修正单独一行；行号与 line_fix 按顺序一一对应。"""

DEFAULT_USER_PROMPT_LINE_FIX = """第一幅图：有问题的页面渲染效果。第二幅图：正确参考渲染效果。
请根据错误 HTML 与两幅参考图，输出 bug 修复方案（不要输出完整 HTML 页面）。

{format_doc}

### 错误 HTML
{html_bug}
"""


def discover_parquet_files(pattern: str) -> list[Path]:
    paths = sorted(Path(p) for p in glob.glob(pattern, recursive=True) if p.endswith(".parquet"))
    if not paths:
        raise FileNotFoundError(f"未找到任何 parquet：glob={pattern!r}")
    return paths


def count_parquet_rows(files: list[Path]) -> int:
    n = 0
    for p in files:
        n += int(pq.ParquetFile(p).metadata.num_rows)
    return n


def _maybe_truncate_html(s: str, max_chars: int | None) -> str:
    if max_chars is None or max_chars <= 0 or len(s) <= max_chars:
        return s
    head = max_chars // 2
    tail = max_chars - head - 50
    return s[:head] + "\n\n... [TRUNCATED] ...\n\n" + s[-tail:]


def format_fix_plan(*, type_: str, line_num: list[int], line_fix: list[str]) -> str:
    """将标签格式化为基准修复方案文本（与 FIX_PLAN_FORMAT_DOC 一致）。"""
    if len(line_num) != len(line_fix):
        raise ValueError(f"line_num 与 line_fix 长度不一致: {len(line_num)} vs {len(line_fix)}")
    if not line_num:
        raise ValueError("line_num 为空，无法构造修复方案标签")
    lines = [f"type: {str(type_).strip()}"]
    for n, fix in zip(line_num, line_fix):
        lines.append(f"{int(n)}|{fix}")
    return "\n".join(lines)


def parse_fix_plan(text: str) -> dict[str, Any]:
    """解析 format_fix_plan 生成的文本（评测/后处理用）。"""
    out: dict[str, Any] = {"type": None, "line_num": [], "line_fix": []}
    for raw in str(text).strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.lower().startswith("type:"):
            out["type"] = line.split(":", 1)[1].strip()
            continue
        if "|" in line:
            num_s, fix = line.split("|", 1)
            out["line_num"].append(int(num_s.strip()))
            out["line_fix"].append(fix)
    return out


def row_to_messages_full_html(
    *,
    html_bug: str,
    html_fine: str,
    image_bug_png: bytes,
    image_fine_png: bytes,
    user_prompt_template: str,
    truncate_html_chars: int | None,
    truncate_assistant_html_chars: int | None = None,
) -> list[dict[str, Any]]:
    """旧任务：输入双图 + 错误 HTML；输出完整正确 HTML。"""
    bug_img = Image.open(io.BytesIO(image_bug_png)).convert("RGB")
    fine_img = Image.open(io.BytesIO(image_fine_png)).convert("RGB")
    hb = _maybe_truncate_html(html_bug, truncate_html_chars)
    hf = _maybe_truncate_html(html_fine, truncate_assistant_html_chars)
    user_text = user_prompt_template.format(html_bug=hb)
    user_content: list[dict[str, Any]] = [
        {"type": "image", "image": bug_img},
        {"type": "image", "image": fine_img},
        {"type": "text", "text": user_text},
    ]
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": hf},
    ]


def row_to_messages_line_fix(
    *,
    html_bug: str,
    image_bug_png: bytes,
    image_fine_png: bytes,
    line_num: list[int],
    line_fix: list[str],
    type_: str,
    user_prompt_template: str | None = None,
    truncate_html_chars: int | None = None,
    format_doc: str | None = None,
) -> list[dict[str, Any]]:
    """新任务：输入 html_bug + 双图；输出 type + line_num/line_fix 修复方案。"""
    bug_img = Image.open(io.BytesIO(image_bug_png)).convert("RGB")
    fine_img = Image.open(io.BytesIO(image_fine_png)).convert("RGB")
    hb = _maybe_truncate_html(html_bug, truncate_html_chars)
    tmpl = user_prompt_template or DEFAULT_USER_PROMPT_LINE_FIX
    doc = format_doc if format_doc is not None else FIX_PLAN_FORMAT_DOC
    user_text = tmpl.format(format_doc=doc, html_bug=hb)
    assistant = format_fix_plan(type_=type_, line_num=line_num, line_fix=line_fix)
    user_content: list[dict[str, Any]] = [
        {"type": "image", "image": bug_img},
        {"type": "image", "image": fine_img},
        {"type": "text", "text": user_text},
    ]
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant},
    ]


def row_to_messages(
    *,
    html_bug: str,
    html_fine: str,
    image_bug_png: bytes,
    image_fine_png: bytes,
    user_prompt_template: str,
    truncate_html_chars: int | None,
    truncate_assistant_html_chars: int | None = None,
) -> list[dict[str, Any]]:
    """兼容旧调用：完整 HTML 修复任务。"""
    return row_to_messages_full_html(
        html_bug=html_bug,
        html_fine=html_fine,
        image_bug_png=image_bug_png,
        image_fine_png=image_fine_png,
        user_prompt_template=user_prompt_template,
        truncate_html_chars=truncate_html_chars,
        truncate_assistant_html_chars=truncate_assistant_html_chars,
    )


def iter_parquet_rows(files: list[Path], *, task: ParquetTask = "full_html") -> Iterator[dict[str, Any]]:
    cols = COLS_LINE_FIX if task == "line_fix" else COLS_FULL_HTML
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1, columns=list(cols)):
            d = batch.to_pydict()
            row: dict[str, Any] = {"_source": str(path)}
            if task == "line_fix":
                row.update(
                    {
                        "html_bug": d["html_bug"][0],
                        "image_bug": d["image_bug"][0],
                        "image_fine": d["image_fine"][0],
                        "line_num": list(d["line_num"][0]),
                        "line_fix": list(d["line_fix"][0]),
                        "type": d["type"][0],
                    }
                )
            else:
                row.update(
                    {
                        "html_fine": d["html_fine"][0],
                        "html_bug": d["html_bug"][0],
                        "image_fine": d["image_fine"][0],
                        "image_bug": d["image_bug"][0],
                    }
                )
            yield row


def _estimate_input_ids_len(html_bug: str, *, image_max_pixels: int | None = None) -> int:
    """粗估 processor 后 input_ids 长度（偏保守，避免漏筛后在 collate 崩溃）。"""
    mx = max(1, int(image_max_pixels or 98304))
    ref_px = 98304
    # 双图 + chat 模板 token 随 image_max_pixels 近似 sqrt 增长
    img_overhead = int(550 + 700 * (mx / ref_px) ** 0.55)
    text_part = int(len(html_bug) * 0.44)
    return text_part + img_overhead


def _rows_generator(
    files: list[str],
    user_prompt_template: str,
    truncate_html_chars: int | None,
    truncate_assistant_html_chars: int | None = None,
    *,
    task: ParquetTask = "full_html",
    fix_plan_format_doc: str | None = None,
    max_seq_length: int | None = None,
    skip_overlong_samples: bool = False,
    image_max_pixels: int | None = None,
) -> Iterator[dict[str, Any]]:
    plist = [Path(f) for f in files]
    skipped = 0
    kept = 0
    for row in iter_parquet_rows(plist, task=task):
        if (
            skip_overlong_samples
            and max_seq_length is not None
            and task == "line_fix"
            and truncate_html_chars is None
        ):
            est = _estimate_input_ids_len(str(row["html_bug"]), image_max_pixels=image_max_pixels)
            # 粗估可能偏低（本次 12657 token 样本估 ~12k），留 1024 token 余量
            if est > int(max_seq_length) - 1024:
                skipped += 1
                continue
        if task == "line_fix":
            msgs = row_to_messages_line_fix(
                html_bug=row["html_bug"],
                image_bug_png=row["image_bug"],
                image_fine_png=row["image_fine"],
                line_num=row["line_num"],
                line_fix=row["line_fix"],
                type_=row["type"],
                user_prompt_template=user_prompt_template or None,
                truncate_html_chars=truncate_html_chars,
                format_doc=fix_plan_format_doc,
            )
        else:
            msgs = row_to_messages_full_html(
                html_bug=row["html_bug"],
                html_fine=row["html_fine"],
                image_bug_png=row["image_bug"],
                image_fine_png=row["image_fine"],
                user_prompt_template=user_prompt_template,
                truncate_html_chars=truncate_html_chars,
                truncate_assistant_html_chars=truncate_assistant_html_chars,
            )
        kept += 1
        yield {"messages": msgs}
    if skip_overlong_samples and skipped:
        logger.info(
            "skip_overlong_samples: 跳过约 %s 条（估计 input_ids > max_seq_length=%s），保留 %s 条",
            skipped,
            max_seq_length,
            kept,
        )


def build_iterable_dataset(
    parquet_glob: str,
    *,
    user_prompt_template: str,
    truncate_html_chars: int | None = None,
    truncate_assistant_html_chars: int | None = None,
    task: ParquetTask = "full_html",
    fix_plan_format_doc: str | None = None,
    max_seq_length: int | None = None,
    skip_overlong_samples: bool = False,
    image_max_pixels: int | None = None,
) -> tuple[IterableDataset, list[Path]]:
    files = discover_parquet_files(parquet_glob)
    ds = IterableDataset.from_generator(
        _rows_generator,
        gen_kwargs={
            "files": [str(f) for f in files],
            "user_prompt_template": user_prompt_template,
            "truncate_html_chars": truncate_html_chars,
            "truncate_assistant_html_chars": truncate_assistant_html_chars,
            "task": task,
            "fix_plan_format_doc": fix_plan_format_doc,
            "max_seq_length": max_seq_length,
            "skip_overlong_samples": skip_overlong_samples,
            "image_max_pixels": image_max_pixels,
        },
    )
    return ds, files


def compute_max_steps(
    *,
    total_rows: int,
    num_epochs: float,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    world_size: int = 1,
) -> int:
    if total_rows <= 0:
        raise ValueError("total_rows 必须为正")
    eff = max(
        1,
        int(per_device_train_batch_size) * max(1, int(world_size)) * max(1, int(gradient_accumulation_steps)),
    )
    steps_per_epoch = (int(total_rows) + eff - 1) // eff
    return max(1, int(float(num_epochs) * steps_per_epoch))

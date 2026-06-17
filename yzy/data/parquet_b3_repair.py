"""方案 B 模块 3：最小化 CSS 修复 Parquet → VLM 训练样本。

默认 **vision_only**：双图 + CSS 片段 + 纯视觉修复指令；**不**将 ``candidates`` / ``defect_type`` 写入 prompt。
``candidates`` 保留在 row/meta 中，供解码约束与消融使用。
"""

from __future__ import annotations

import io
import json
import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
from datasets import IterableDataset
from PIL import Image

from .parquet_b2_localization import _load_b2_image
from .parquet_html_repair import count_parquet_rows, discover_parquet_files

logger = logging.getLogger(__name__)

B3PromptMode = Literal["vision_only", "with_type", "full", "images_only", "with_candidates"]

COL_IMAGE_BUG = ("image_bug", "image-bug")
COL_IMAGE_FINE = ("image_fine", "image-fine")
COL_GT_REPAIR = ("gt_repair_xml", "gt-repair-xml")
COL_CSS_SNIPPET = ("css_snippet", "css-snippet")
COL_CANDIDATES = ("candidates",)
COL_DEFECT_TYPE = ("defect_type", "defect-type")
COL_SELECTOR = ("selector",)
COL_PROPAGATION = ("propagation",)

REPAIR_FORMAT_DOC = """输出格式（严格遵守，只输出 XML，不要 markdown 或其它说明）：
<repair>
  <property>CSS 属性名</property>
  <old_value>修改前的值</old_value>
  <new_value>修改后的值</new_value>
</repair>

说明：对比两幅裁剪图与 CSS 片段，找出与参考不一致的属性并给出旧值与新值。"""

DEFAULT_USER_PROMPT_VISION_ONLY = """[REPAIR]
第一幅图：缺陷页裁剪截图。第二幅图：正确参考截图。
以下为当前目标元素的 CSS 规则片段（可能不完整）：
{css_snippet}

请根据两幅图的视觉差异与片段中的取值，判断应修改哪一个 CSS 属性，并输出旧值与新值。

{format_doc}"""

DEFAULT_USER_PROMPT_WITH_TYPE = """[REPAIR]
第一幅图：缺陷页裁剪截图。第二幅图：正确参考截图。
缺陷类型提示：{defect_type}
以下为当前目标元素的 CSS 规则片段（可能不完整）：
{css_snippet}

请根据两幅图的视觉差异与片段中的取值，判断应修改哪一个 CSS 属性，并输出旧值与新值。

{format_doc}"""

DEFAULT_USER_PROMPT_IMAGES_ONLY = """[REPAIR]
第一幅图：缺陷页裁剪截图。第二幅图：正确参考截图。

请仅根据两幅图的视觉差异，判断应修改哪一个 CSS 属性，并输出旧值与新值。

{format_doc}"""

DEFAULT_USER_PROMPT_WITH_CANDIDATES = """[REPAIR]
第一幅图：缺陷页裁剪截图。第二幅图：正确参考截图。
以下为当前目标元素的 CSS 规则片段（可能不完整）：
{css_snippet}

候选可修改属性（从中选择其一）：{candidates}

请根据两幅图的视觉差异与片段中的取值，判断应修改哪一个 CSS 属性，并输出旧值与新值。

{format_doc}"""

DEFAULT_USER_PROMPT_FULL = """[REPAIR]
第一幅图：缺陷页裁剪截图。第二幅图：正确参考截图。
工程辅助信息（可选参考，仍以视觉与片段为主）：
- 缺陷类型 defect-type = {defect_type}
- 选择器 selector = {selector}
- 传播 propagation = {propagation}
CSS 规则片段：
{css_snippet}

{format_doc}"""


def _pick(d: dict[str, Any], names: tuple[str, ...], default: Any = None) -> Any:
    for n in names:
        if n in d:
            return d[n]
    return default


def _unwrap_cell(val: Any) -> Any:
    if isinstance(val, list):
        if len(val) == 0:
            return None
        return val[0]
    return val


def _normalize_parquet_row(raw: dict[str, Any]) -> dict[str, Any]:
    snippet = _unwrap_cell(_pick(raw, COL_CSS_SNIPPET, ""))
    return {
        "image_bug": _unwrap_cell(_pick(raw, COL_IMAGE_BUG)),
        "image_fine": _unwrap_cell(_pick(raw, COL_IMAGE_FINE)),
        "gt_repair_xml": str(_unwrap_cell(_pick(raw, COL_GT_REPAIR, "")) or "").strip(),
        "css_snippet": str(snippet or "").strip(),
        "candidates": _unwrap_cell(_pick(raw, COL_CANDIDATES)),
        "defect_type": _unwrap_cell(_pick(raw, COL_DEFECT_TYPE)),
        "selector": _unwrap_cell(_pick(raw, COL_SELECTOR)),
        "propagation": _unwrap_cell(_pick(raw, COL_PROPAGATION)),
        "property": _unwrap_cell(_pick(raw, ("property",))),
        "bug_value": _unwrap_cell(_pick(raw, ("bug_value", "bug-value"))),
        "fine_value": _unwrap_cell(_pick(raw, ("fine_value", "fine-value"))),
        "strategy_idx": _unwrap_cell(_pick(raw, ("strategy_idx", "strategy-idx"))),
        "snippet_empty": _unwrap_cell(_pick(raw, ("snippet_empty", "snippet-empty"))),
    }


def candidates_list(candidates: Any) -> list[str]:
    if candidates is None:
        return []
    raw = candidates
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if x is not None and str(x).strip()]
    return []


def default_format_doc_for_mode(prompt_mode: B3PromptMode | str) -> str:
    return REPAIR_FORMAT_DOC


def format_user_prompt_b3(
    *,
    prompt_mode: B3PromptMode | str,
    css_snippet: str,
    defect_type: Any = None,
    selector: Any = None,
    propagation: Any = None,
    candidates: Any = None,
    user_prompt_template: str | None = None,
    format_doc: str | None = None,
) -> str:
    mode = str(prompt_mode).strip().lower()
    doc = format_doc if format_doc is not None else default_format_doc_for_mode(mode)
    if mode == "images_only":
        tmpl = user_prompt_template or DEFAULT_USER_PROMPT_IMAGES_ONLY
        return tmpl.format(format_doc=doc)
    snippet_display = str(css_snippet or "").strip()
    if not snippet_display:
        snippet_display = "(空片段，请主要依据两幅图的视觉差异判断)"
    if mode == "with_candidates":
        cands = candidates_list(candidates)
        cands_display = ", ".join(cands) if cands else "(无候选列表)"
        tmpl = user_prompt_template or DEFAULT_USER_PROMPT_WITH_CANDIDATES
        return tmpl.format(
            format_doc=doc,
            css_snippet=snippet_display,
            candidates=cands_display,
        )
    if mode == "full":
        tmpl = user_prompt_template or DEFAULT_USER_PROMPT_FULL
        return tmpl.format(
            format_doc=doc,
            defect_type=str(defect_type or ""),
            selector=str(selector or ""),
            propagation=str(propagation or ""),
            css_snippet=snippet_display,
        )
    if mode == "with_type":
        tmpl = user_prompt_template or DEFAULT_USER_PROMPT_WITH_TYPE
        return tmpl.format(
            format_doc=doc,
            defect_type=str(defect_type or ""),
            css_snippet=snippet_display,
        )
    tmpl = user_prompt_template or DEFAULT_USER_PROMPT_VISION_ONLY
    return tmpl.format(format_doc=doc, css_snippet=snippet_display)


def _extract_xml_block(text: str, root_tag: str = "repair") -> str | None:
    s = str(text).strip()
    pat = rf"<{root_tag}>.*?</{root_tag}>"
    m = re.search(pat, s, flags=re.DOTALL | re.IGNORECASE)
    return m.group(0) if m else None


def _norm_css_value(v: str | None) -> str:
    if v is None:
        return ""
    return " ".join(str(v).strip().split())


def parse_repair_xml(text: str) -> dict[str, str | bool | None]:
    out: dict[str, str | bool | None] = {
        "property": None,
        "old_value": None,
        "new_value": None,
        "parse_ok": False,
    }
    block = _extract_xml_block(text)
    if not block:
        return out
    try:
        root = ET.fromstring(block)
    except ET.ParseError:
        return out
    if root.tag.lower() != "repair":
        return out

    def _child(tag: str) -> str | None:
        for el in root:
            if el.tag.lower().replace("_", "-") == tag.replace("_", "-"):
                t = (el.text or "").strip()
                return t if t else None
        return None

    prop = _child("property")
    out["property"] = prop.lower() if prop else None
    out["old_value"] = _norm_css_value(_child("old_value"))
    out["new_value"] = _norm_css_value(_child("new_value"))
    out["parse_ok"] = True
    return out


def compare_repair(gold_text: str, pred_text: str) -> dict[str, bool]:
    g = parse_repair_xml(gold_text)
    p = parse_repair_xml(pred_text)
    if not g["parse_ok"] or not p["parse_ok"]:
        return {
            "parse_ok": False,
            "strict_ok": False,
            "property_ok": False,
            "old_value_ok": False,
            "new_value_ok": False,
        }
    property_ok = g["property"] == p["property"]
    old_ok = g["old_value"] == p["old_value"]
    new_ok = g["new_value"] == p["new_value"]
    return {
        "parse_ok": True,
        "property_ok": property_ok,
        "old_value_ok": old_ok,
        "new_value_ok": new_ok,
        "strict_ok": property_ok and old_ok and new_ok,
    }


def aggregate_b3_metrics(per_sample: list[dict[str, bool]]) -> dict[str, float]:
    n = len(per_sample)
    if n == 0:
        return {"eval_b3_samples": 0.0}

    def rate(key: str) -> float:
        return sum(1 for r in per_sample if r.get(key)) / n

    return {
        "eval_b3_samples": float(n),
        "eval_b3_strict_acc": rate("strict_ok"),
        "eval_b3_parse_rate": rate("parse_ok"),
        "eval_b3_property_acc": rate("property_ok"),
        "eval_b3_old_value_acc": rate("old_value_ok"),
        "eval_b3_new_value_acc": rate("new_value_ok"),
    }


def iter_b3_parquet_rows(files: list[Path]) -> Iterator[dict[str, Any]]:
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1):
            d = batch.to_pydict()
            row = _normalize_parquet_row(d)
            row["_source"] = str(path)
            if not row["image_bug"] or not row["image_fine"]:
                continue
            if not row["gt_repair_xml"]:
                continue
            yield row


def row_to_messages_b3_repair(
    *,
    image_bug_png: bytes,
    image_fine_png: bytes,
    gt_repair_xml: str,
    prompt_mode: B3PromptMode = "vision_only",
    css_snippet: str = "",
    defect_type: Any = None,
    selector: Any = None,
    propagation: Any = None,
    candidates: Any = None,
    user_prompt_template: str | None = None,
    format_doc: str | None = None,
) -> list[dict[str, Any]]:
    bug_img = _load_b2_image(image_bug_png)
    fine_img = _load_b2_image(image_fine_png)
    mode = str(prompt_mode).strip().lower()
    snippet_use = "" if mode == "images_only" else css_snippet
    user_text = format_user_prompt_b3(
        prompt_mode=prompt_mode,
        css_snippet=snippet_use,
        defect_type=defect_type,
        selector=selector,
        propagation=propagation,
        candidates=candidates,
        user_prompt_template=user_prompt_template,
        format_doc=format_doc,
    )
    user_content: list[dict[str, Any]] = [
        {"type": "image", "image": bug_img},
        {"type": "image", "image": fine_img},
        {"type": "text", "text": user_text},
    ]
    assistant = str(gt_repair_xml).strip()
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant},
    ]


def _rows_generator_b3(
    files: list[str],
    *,
    prompt_mode: B3PromptMode,
    user_prompt_template: str | None,
    format_doc: str | None,
) -> Iterator[dict[str, Any]]:
    plist = [Path(f) for f in files]
    kept = 0
    for row in iter_b3_parquet_rows(plist):
        msgs = row_to_messages_b3_repair(
            image_bug_png=row["image_bug"],
            image_fine_png=row["image_fine"],
            gt_repair_xml=row["gt_repair_xml"],
            prompt_mode=prompt_mode,
            css_snippet=row.get("css_snippet", ""),
            defect_type=row.get("defect_type") if prompt_mode in {"with_type", "full"} else None,
            selector=row.get("selector") if prompt_mode == "full" else None,
            propagation=row.get("propagation") if prompt_mode == "full" else None,
            candidates=row.get("candidates") if prompt_mode == "with_candidates" else None,
            user_prompt_template=user_prompt_template,
            format_doc=format_doc,
        )
        kept += 1
        yield {
            "messages": msgs,
            "meta": {
                "candidates": row.get("candidates"),
                "defect_type": row.get("defect_type"),
                "selector": row.get("selector"),
                "propagation": row.get("propagation"),
                "property": row.get("property"),
                "strategy_idx": row.get("strategy_idx"),
                "snippet_empty": row.get("snippet_empty"),
            },
        }
    logger.info("b3_repair: 加载 %s 条样本 (prompt_mode=%s)", kept, prompt_mode)


def build_b3_iterable_dataset(
    parquet_glob: str,
    *,
    prompt_mode: B3PromptMode = "vision_only",
    user_prompt_template: str | None = None,
    format_doc: str | None = None,
) -> tuple[IterableDataset, list[Path]]:
    files = discover_parquet_files(parquet_glob)
    ds = IterableDataset.from_generator(
        _rows_generator_b3,
        gen_kwargs={
            "files": [str(f) for f in files],
            "prompt_mode": prompt_mode,
            "user_prompt_template": user_prompt_template,
            "format_doc": format_doc,
        },
    )
    return ds, files


def count_b3_rows(parquet_glob: str) -> int:
    return count_parquet_rows(discover_parquet_files(parquet_glob))

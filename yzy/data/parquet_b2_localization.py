"""方案 B 模块 2：分层定位 Parquet → VLM 训练样本。

默认 **vision_only** 输入（仅双图 + 纯视觉指令），不把 colour-map / parent-selector / depth 喂给模型。
完整字段保留在 row 中，供 pipeline 与 ``prompt_mode=full`` 实验使用。
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
from datasets import IterableDataset
from PIL import Image

from .parquet_html_repair import count_parquet_rows, discover_parquet_files

logger = logging.getLogger(__name__)

B2PromptMode = Literal["vision_only", "full", "vision_only_no_type"]

# Parquet 列名（兼容 kebab / snake）
COL_IMAGE_REFER = ("image_refer", "image-refer")
COL_IMAGE_OUTLINE = ("image_outline", "image-outline")
COL_GT_XML = ("gt_xml", "gt-xml")
COL_COLOUR_MAP = ("colour_map", "colour-map", "color_map", "color-map")
COL_PARENT_SELECTOR = ("parent_selector", "parent-selector")
COL_DEPTH = ("depth",)
COL_TARGET_SELECTOR = ("target_selector", "target-selector")
COL_PROPAGATION = ("propagation",)
COL_LEVEL = ("level",)

LOCALIZATION_FORMAT_DOC = """输出格式（严格遵守，只输出 XML，不要 markdown 或其它说明）：
<localization>
  <target-colour>颜色名或 none</target-colour>
  <drill>container、child 或 abort（子层需继续下钻时用 child）</drill>
  <defect-type>layout、style、size、stacking 或 none</defect-type>
</localization>

说明：对比两幅裁剪图，找出与参考图不一致的彩色 outline 区域；若无明显差异则 abort。"""

LOCALIZATION_FORMAT_DOC_NO_DEFECT_TYPE = """输出格式（严格遵守，只输出 XML，不要 markdown 或其它说明）：
<localization>
  <target-colour>颜色名或 none</target-colour>
  <drill>container、child 或 abort（子层需继续下钻时用 child）</drill>
</localization>

说明：对比两幅裁剪图，找出与参考图不一致的彩色 outline 区域；若无明显差异则 abort。"""

DEFAULT_USER_PROMPT_VISION_ONLY = """[DIAGNOSE]
第一幅图：带彩色 outline 框的当前层截图（缺陷页）。
第二幅图：正确参考截图（同一裁剪区域）。
请仅根据两幅图的视觉差异，判断哪一颜色的框与参考不一致、是否需要向子层继续定位、以及缺陷类型初判。

{format_doc}"""

DEFAULT_USER_PROMPT_VISION_ONLY_NO_DEFECT_TYPE = """[DIAGNOSE]
第一幅图：带彩色 outline 框的当前层截图（缺陷页）。
第二幅图：正确参考截图（同一裁剪区域）。
请仅根据两幅图的视觉差异，判断哪一颜色的框与参考不一致、以及是否需要向子层继续定位。

{format_doc}"""

DEFAULT_USER_PROMPT_FULL = """[DIAGNOSE]
第一幅图：带彩色 outline 框的当前层截图。第二幅图：正确参考截图。
以下为工程辅助信息（可选参考，仍以视觉对比为主）：
- 递归深度 depth = {depth}
- 父节点选择器 parent-selector = {parent_selector}
- 本层颜色映射 colour-map = {colour_map}

{format_doc}"""


def _pick(d: dict[str, Any], names: tuple[str, ...], default: Any = None) -> Any:
    for n in names:
        if n in d:
            return d[n]
    return default


def _unwrap_cell(val: Any) -> Any:
    """pyarrow batch.to_pydict() 每列是长度 1 的 list，取出标量。"""
    if isinstance(val, list):
        if len(val) == 0:
            return None
        return val[0]
    return val


def _normalize_parquet_row(raw: dict[str, Any]) -> dict[str, Any]:
    """将单条 batch pydict 转为统一 snake_case 字段。"""
    gt = _unwrap_cell(_pick(raw, COL_GT_XML, ""))
    return {
        "image_refer": _unwrap_cell(_pick(raw, COL_IMAGE_REFER)),
        "image_outline": _unwrap_cell(_pick(raw, COL_IMAGE_OUTLINE)),
        "gt_xml": str(gt or "").strip(),
        "colour_map": _unwrap_cell(_pick(raw, COL_COLOUR_MAP)),
        "parent_selector": _unwrap_cell(_pick(raw, COL_PARENT_SELECTOR)),
        "depth": _unwrap_cell(_pick(raw, COL_DEPTH)),
        "target_selector": _unwrap_cell(_pick(raw, COL_TARGET_SELECTOR)),
        "propagation": _unwrap_cell(_pick(raw, COL_PROPAGATION)),
        "level": _unwrap_cell(_pick(raw, COL_LEVEL)),
    }


def _colour_map_to_str(val: Any) -> str:
    if val is None:
        return "{}"
    if isinstance(val, str):
        return val.strip() or "{}"
    return json.dumps(val, ensure_ascii=False)


def colour_map_n(colour_map: Any) -> int:
    raw = colour_map
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return 0
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            return 0
    if isinstance(raw, dict):
        return len(raw)
    return 0


def b2_oversample_repeat(row: dict[str, Any], oversample: dict[str, Any] | None) -> int:
    """按 n_colours / 金标非 none 计算本条样本重复次数。"""
    if not oversample:
        return 1
    repeat = 1
    n = colour_map_n(row.get("colour_map"))
    min2 = int(oversample.get("min_n_colours", 2))
    if n >= min2:
        repeat = max(repeat, int(oversample.get("repeat", 1)))
    min3 = int(oversample.get("min_n_colours_3", 3))
    if n >= min3:
        repeat = max(repeat, int(oversample.get("repeat_3", 1)))
    gold_colour = parse_localization_xml(strip_defect_type_from_xml(row.get("gt_xml", ""))).get(
        "target_colour"
    )
    if gold_colour and gold_colour != "none":
        repeat *= max(1, int(oversample.get("repeat_gold_not_none", 1)))
    return max(1, repeat)


def count_b2_rows_weighted(files: list[Path], oversample: dict[str, Any] | None) -> int:
    total = 0
    for row in iter_b2_parquet_rows(files):
        total += b2_oversample_repeat(row, oversample)
    return total


def _pad_image_aspect_ratio(img: Image.Image, max_ratio: float = 199.0) -> Image.Image:
    """Qwen2-VL smart_resize 要求长宽比 < 200；极窄裁图需白边填充。"""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    ratio = max(w, h) / min(w, h)
    if ratio <= max_ratio:
        return img
    if w >= h:
        new_h = max(h, int(math.ceil(w / max_ratio)))
        canvas = Image.new("RGB", (w, new_h), (255, 255, 255))
        canvas.paste(img, (0, (new_h - h) // 2))
        return canvas
    new_w = max(w, int(math.ceil(h / max_ratio)))
    canvas = Image.new("RGB", (new_w, h), (255, 255, 255))
    canvas.paste(img, ((new_w - w) // 2, 0))
    return canvas


def _load_b2_image(png_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return _pad_image_aspect_ratio(img)


def b2_omit_defect_type(prompt_mode: B2PromptMode | str) -> bool:
    return str(prompt_mode).strip().lower() == "vision_only_no_type"


def default_format_doc_for_mode(prompt_mode: B2PromptMode | str) -> str:
    if b2_omit_defect_type(prompt_mode):
        return LOCALIZATION_FORMAT_DOC_NO_DEFECT_TYPE
    return LOCALIZATION_FORMAT_DOC


def format_user_prompt(
    *,
    prompt_mode: B2PromptMode,
    depth: Any = None,
    parent_selector: Any = None,
    colour_map: Any = None,
    user_prompt_template: str | None = None,
    format_doc: str | None = None,
) -> str:
    doc = format_doc if format_doc is not None else default_format_doc_for_mode(prompt_mode)
    if prompt_mode == "full":
        tmpl = user_prompt_template or DEFAULT_USER_PROMPT_FULL
        return tmpl.format(
            format_doc=doc,
            depth=depth if depth is not None else "",
            parent_selector=str(parent_selector or ""),
            colour_map=_colour_map_to_str(colour_map),
        )
    if prompt_mode == "vision_only_no_type":
        tmpl = user_prompt_template or DEFAULT_USER_PROMPT_VISION_ONLY_NO_DEFECT_TYPE
        return tmpl.format(format_doc=doc)
    tmpl = user_prompt_template or DEFAULT_USER_PROMPT_VISION_ONLY
    return tmpl.format(format_doc=doc)


def row_to_messages_b2_localization(
    *,
    image_refer_png: bytes,
    image_outline_png: bytes,
    gt_xml: str,
    prompt_mode: B2PromptMode = "vision_only",
    depth: Any = None,
    parent_selector: Any = None,
    colour_map: Any = None,
    user_prompt_template: str | None = None,
    format_doc: str | None = None,
) -> list[dict[str, Any]]:
    """输入双图；输出 gt-xml 字符串（assistant）。"""
    refer_img = _load_b2_image(image_refer_png)
    outline_img = _load_b2_image(image_outline_png)
    user_text = format_user_prompt(
        prompt_mode=prompt_mode,
        depth=depth,
        parent_selector=parent_selector,
        colour_map=colour_map,
        user_prompt_template=user_prompt_template,
        format_doc=format_doc,
    )
    # 与方案 A 一致：第一幅为缺陷侧，第二幅为参考
    user_content: list[dict[str, Any]] = [
        {"type": "image", "image": outline_img},
        {"type": "image", "image": refer_img},
        {"type": "text", "text": user_text},
    ]
    assistant = str(gt_xml).strip()
    if b2_omit_defect_type(prompt_mode):
        assistant = strip_defect_type_from_xml(assistant)
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant},
    ]


def strip_defect_type_from_xml(text: str) -> str:
    """从 localization XML 中移除 ``<defect-type>`` 子节点（训练/评测标签对齐用）。"""
    block = _extract_xml_block(text)
    if not block:
        return str(text).strip()
    try:
        root = ET.fromstring(block)
    except ET.ParseError:
        return str(text).strip()
    if root.tag.lower() != "localization":
        return str(text).strip()
    for el in list(root):
        if el.tag.lower().replace("_", "-") == "defect-type":
            root.remove(el)
    return ET.tostring(root, encoding="unicode")


def _extract_xml_block(text: str) -> str | None:
    s = str(text).strip()
    m = re.search(r"<localization>.*?</localization>", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(0)
    return None


def parse_localization_xml(text: str) -> dict[str, str | None]:
    """解析模型或标签中的 localization XML。"""
    out: dict[str, str | None] = {
        "target_colour": None,
        "drill": None,
        "defect_type": None,
        "parse_ok": False,
    }
    block = _extract_xml_block(text)
    if not block:
        return out
    try:
        # ElementTree 需要单一根
        root = ET.fromstring(block)
    except ET.ParseError:
        return out
    if root.tag.lower() != "localization":
        return out

    def _child(tag: str) -> str | None:
        for el in root:
            if el.tag.lower().replace("_", "-") == tag.replace("_", "-"):
                t = (el.text or "").strip()
                return t.lower() if t else None
        return None

    out["target_colour"] = _child("target-colour")
    out["drill"] = _normalize_drill(_child("drill"))
    out["defect_type"] = _child("defect-type")
    out["parse_ok"] = True
    return out


def _normalize_drill(v: str | None) -> str | None:
    if v is None:
        return None
    v = v.strip().lower()
    if v in {"drill", "child", "down", "deeper"}:
        return "child"
    return v


def compare_localization(
    gold_text: str,
    pred_text: str,
    *,
    include_defect_type: bool = True,
) -> dict[str, bool]:
    """字段级与 strict 比较；``include_defect_type=False`` 时 strict 仅看 colour + drill。"""
    gold_use = gold_text if include_defect_type else strip_defect_type_from_xml(gold_text)
    g = parse_localization_xml(gold_use)
    p = parse_localization_xml(pred_text)
    parse_ok = bool(p["parse_ok"])
    if not g["parse_ok"]:
        out: dict[str, bool] = {
            "parse_ok": parse_ok,
            "strict_ok": False,
            "target_colour_ok": False,
            "drill_ok": False,
        }
        if include_defect_type:
            out["defect_type_ok"] = False
        return out
    tc = (g["target_colour"] == p["target_colour"]) if parse_ok else False
    dr = (g["drill"] == p["drill"]) if parse_ok else False
    if include_defect_type:
        dt = (g["defect_type"] == p["defect_type"]) if parse_ok else False
        strict_ok = bool(parse_ok and tc and dr and dt)
        return {
            "parse_ok": parse_ok,
            "strict_ok": strict_ok,
            "target_colour_ok": tc,
            "drill_ok": dr,
            "defect_type_ok": dt,
        }
    return {
        "parse_ok": parse_ok,
        "strict_ok": bool(parse_ok and tc and dr),
        "target_colour_ok": tc,
        "drill_ok": dr,
    }


def aggregate_b2_metrics(
    samples: list[dict[str, bool]],
    *,
    include_defect_type: bool = True,
) -> dict[str, float]:
    n = len(samples)
    if n == 0:
        return {}

    def rate(key: str) -> float:
        return sum(1 for s in samples if s.get(key)) / n

    metrics: dict[str, float] = {
        "eval_b2_samples": float(n),
        "eval_b2_strict_acc": rate("strict_ok"),
        "eval_b2_parse_rate": rate("parse_ok"),
        "eval_b2_target_colour_acc": rate("target_colour_ok"),
        "eval_b2_drill_acc": rate("drill_ok"),
    }
    if include_defect_type:
        metrics["eval_b2_defect_type_acc"] = rate("defect_type_ok")
    return metrics


def iter_b2_parquet_rows(files: list[Path]) -> Iterator[dict[str, Any]]:
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1):
            d = batch.to_pydict()
            row = _normalize_parquet_row(d)
            row["_source"] = str(path)
            if not row["image_refer"] or not row["image_outline"]:
                continue
            if not row["gt_xml"]:
                continue
            yield row


def _rows_generator_b2(
    files: list[str],
    *,
    prompt_mode: B2PromptMode,
    user_prompt_template: str | None,
    format_doc: str | None,
    b2_oversample: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    plist = [Path(f) for f in files]
    kept = 0
    for row in iter_b2_parquet_rows(plist):
        msgs = row_to_messages_b2_localization(
            image_refer_png=row["image_refer"],
            image_outline_png=row["image_outline"],
            gt_xml=row["gt_xml"],
            prompt_mode=prompt_mode,
            depth=row.get("depth"),
            parent_selector=row.get("parent_selector"),
            colour_map=row.get("colour_map"),
            user_prompt_template=user_prompt_template,
            format_doc=format_doc,
        )
        sample = {
            "messages": msgs,
            "meta": {
                "target_selector": row.get("target_selector"),
                "propagation": row.get("propagation"),
                "level": row.get("level"),
                "depth": row.get("depth"),
                "colour_map": row.get("colour_map"),
                "parent_selector": row.get("parent_selector"),
            },
        }
        repeat = b2_oversample_repeat(row, b2_oversample)
        for _ in range(repeat):
            kept += 1
            yield sample
    logger.info(
        "b2_localization: 加载 %s 条样本 (prompt_mode=%s, oversample=%s)",
        kept,
        prompt_mode,
        bool(b2_oversample),
    )


def build_b2_iterable_dataset(
    parquet_glob: str,
    *,
    prompt_mode: B2PromptMode = "vision_only",
    user_prompt_template: str | None = None,
    format_doc: str | None = None,
    b2_oversample: dict[str, Any] | None = None,
) -> tuple[IterableDataset, list[Path]]:
    files = discover_parquet_files(parquet_glob)
    ds = IterableDataset.from_generator(
        _rows_generator_b2,
        gen_kwargs={
            "files": [str(f) for f in files],
            "prompt_mode": prompt_mode,
            "user_prompt_template": user_prompt_template,
            "format_doc": format_doc,
            "b2_oversample": b2_oversample,
        },
    )
    return ds, files


def count_b2_rows(parquet_glob: str) -> int:
    return count_parquet_rows(discover_parquet_files(parquet_glob))

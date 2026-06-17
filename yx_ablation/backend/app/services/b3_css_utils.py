"""B3 Pipeline CSS 工具：与 L1 parquet_b3 训练分布对齐的属性白名单与解析。"""

from __future__ import annotations

import re

# 与训练数据常见 repair 属性集对齐（layout + style + size + stacking）
B3_REPAIR_PROPERTIES: frozenset[str] = frozenset(
    {
        "flex-direction",
        "justify-content",
        "align-items",
        "align-content",
        "flex-wrap",
        "margin",
        "margin-top",
        "margin-right",
        "margin-bottom",
        "margin-left",
        "padding",
        "padding-top",
        "padding-right",
        "padding-bottom",
        "padding-left",
        "gap",
        "color",
        "background",
        "background-color",
        "font-size",
        "font-weight",
        "line-height",
        "opacity",
        "width",
        "height",
        "min-width",
        "min-height",
        "max-width",
        "max-height",
        "overflow",
        "z-index",
        "position",
        "top",
        "left",
        "right",
        "bottom",
        "display",
        "border",
        "border-radius",
        "text-align",
        "vertical-align",
        "box-shadow",
    }
)

_NOISE_PREFIXES = ("animation", "transition", "offset", "-webkit", "-moz", "-ms")


def is_b3_repair_property(prop: str) -> bool:
    p = prop.strip().lower()
    if not p:
        return False
    if any(p.startswith(prefix) for prefix in _NOISE_PREFIXES):
        return False
    return p in B3_REPAIR_PROPERTIES


def parse_declarations_from_block(css_block: str) -> dict[str, str]:
    """从 CSS 块（单行或多行）解析 property -> value。"""
    merged: dict[str, str] = {}
    body = css_block
    if "{" in css_block and "}" in css_block:
        body = css_block.split("{", 1)[1].rsplit("}", 1)[0]
    for part in body.split(";"):
        if ":" not in part:
            continue
        prop, val = part.split(":", 1)
        prop = prop.strip().lower()
        if not is_b3_repair_property(prop):
            continue
        merged[prop] = val.strip()
    return merged


def extract_candidate_properties(css_block: str) -> list[str]:
    """从 css_snippet 提取 B3 candidates 列表（支持 Playwright 单行合并声明）。"""
    props: list[str] = []
    seen: set[str] = set()
    for prop in parse_declarations_from_block(css_block):
        if prop not in seen:
            seen.add(prop)
            props.append(prop)
    if props:
        return props
    # 兜底：正则扫描
    for match in re.finditer(r"([a-zA-Z][a-zA-Z0-9-]*)\s*:", css_block):
        prop = match.group(1).strip().lower()
        if not is_b3_repair_property(prop) or prop in seen:
            continue
        seen.add(prop)
        props.append(prop)
    return props


def build_snippet_from_declarations(selector: str, declarations: dict[str, str]) -> str:
    if not declarations:
        return ""
    inner = " ".join(f"{p}: {v};" for p, v in declarations.items())
    snippet = f"{selector} {{ {inner} }}"
    return snippet[:2000] if len(snippet) > 2000 else snippet

from __future__ import annotations

import re

from backend.app.schemas import DOMNode


def locate_css_lines(code: str, node: DOMNode) -> str:
    """定位节点在源码中最匹配的 CSS 规则行号范围（优先 id > class > tag，取最长匹配）。"""
    lines = code.splitlines()
    if not lines:
        return ""

    selectors: list[tuple[int, str]] = []
    if node.id_attr:
        selectors.append((300, f"#{node.id_attr}"))
    if node.classes:
        for cls in node.classes:
            if cls:
                selectors.append((200, f".{cls}"))
        if len(node.classes) > 1:
            selectors.append((220, "." + ".".join(node.classes)))
    if node.tag_name:
        selectors.append((100, node.tag_name))

    best: tuple[int, int, int] | None = None  # score, start_line, end_line

    for base_score, selector in selectors:
        for idx, line in enumerate(lines, start=1):
            if not _selector_matches_line(selector, line):
                continue
            end_line = _find_block_end(lines, idx)
            score = base_score + len(selector)
            if best is None or score > best[0]:
                best = (score, idx, end_line)

    if best is None:
        return ""
    return f"{best[1]}-{best[2]}"


def _selector_matches_line(selector: str, line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("/*"):
        return False
    if selector.startswith("#") or selector.startswith("."):
        return selector in stripped
    pattern = r"(?:^|[,{;\s])" + re.escape(selector) + r"(?:\s*[,{:\s]|$)"
    return re.search(pattern, stripped) is not None


def _find_block_end(lines: list[str], start_line: int) -> int:
    opened = 0
    seen_brace = False
    for i in range(start_line - 1, len(lines)):
        opened += lines[i].count("{")
        opened -= lines[i].count("}")
        if "{" in lines[i]:
            seen_brace = True
        if seen_brace and opened <= 0:
            return i + 1
    return min(len(lines), start_line + 8)

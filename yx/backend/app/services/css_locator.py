from __future__ import annotations

from backend.app.schemas import DOMNode


def locate_css_lines(code: str, node: DOMNode) -> str:
    lines = code.splitlines()
    selectors = []

    if node.id_attr:
        selectors.append(f"#{node.id_attr}")

    selectors.extend(f".{class_name}" for class_name in node.classes)
    selectors.append(node.tag_name)

    best_line = None
    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if any(selector in stripped for selector in selectors):
            best_line = index
            break

    if best_line is None:
        return "未命中"

    end_line = _find_block_end(lines, best_line)
    return f"{best_line}-{end_line}"


def _find_block_end(lines: list[str], start_line: int) -> int:
    opened = 0
    seen_brace = False

    for index in range(start_line - 1, len(lines)):
        opened += lines[index].count("{")
        opened -= lines[index].count("}")
        if "{" in lines[index]:
            seen_brace = True
        if seen_brace and opened <= 0:
            return index + 1

    return min(len(lines), start_line + 4)

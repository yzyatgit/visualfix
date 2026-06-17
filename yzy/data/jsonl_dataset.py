from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset

from ..common.io_util import iter_jsonl


def _normalize_record(obj: dict[str, Any], images_key: str | None) -> dict[str, Any]:
    if "messages" not in obj:
        raise KeyError("Each JSONL object must contain key 'messages' (OpenAI-style chat list).")
    messages = obj["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")

    row: dict[str, Any] = {"messages": messages}
    if images_key and images_key in obj:
        row["images"] = obj[images_key]
    elif "images" in obj:
        row["images"] = obj["images"]
    return row


def load_chat_jsonl(
    path: Path | str,
    *,
    images_key: str | None = None,
) -> Dataset:
    # 每行：messages（对话）+ 可选 images（输入图像路径列表，字符串）。
    # 也可不写 images，而在 messages 的 content 里直接用 Qwen 多模态块（含 image 路径，训练时会被替换为 PIL）。
    rows: list[dict[str, Any]] = []
    for obj in iter_jsonl(path):
        rows.append(_normalize_record(obj, images_key))
    return Dataset.from_list(rows)

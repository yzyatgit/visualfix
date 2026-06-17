from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from PIL import Image

# Processor（TF 5.8+）可能产出，但 GenerationMixin.generate 会拒绝的字段
_GENERATE_DROP_KEYS = frozenset({"mm_token_type_ids"})


def filter_generate_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """去掉 ``model.generate`` 不接受的 processor 输出键。"""
    return {k: v for k, v in inputs.items() if k not in _GENERATE_DROP_KEYS}


def _as_str_content(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    return None


def inject_images_into_messages(
    messages: list[dict[str, Any]],
    image_paths: list[str],
) -> list[dict[str, Any]]:
    """把 ``images`` 中的本地路径注入到首条「字符串型 user 内容」前（Qwen2.5-VL 多模态习惯：先图后文）。"""
    if not image_paths:
        return copy.deepcopy(messages)

    resolved: list[Image.Image] = []
    for p in image_paths:
        pp = Path(p).expanduser()
        if not pp.is_file():
            raise FileNotFoundError(f"图像文件不存在: {pp}")
        resolved.append(Image.open(pp).convert("RGB"))

    out = copy.deepcopy(messages)
    injected = False
    for msg in out:
        if msg.get("role") != "user":
            continue
        text = _as_str_content(msg.get("content"))
        if text is None:
            continue
        blocks: list[dict[str, Any]] = [{"type": "image", "image": im} for im in resolved]
        blocks.append({"type": "text", "text": text})
        msg["content"] = blocks
        injected = True
        break

    if not injected:
        raise ValueError(
            "提供了 images，但未找到可注入的首条「role=user 且 content 为字符串」的消息；"
            "请改为字符串型 user 文本，或直接在 messages 里写好多模态 content 列表。"
        )
    return out


def resolve_message_images_inplace(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """路径型 image 读盘为 PIL；已是 PIL 的只做浅拷贝引用，避免 deepcopy 整图。"""
    out: list[dict[str, Any]] = []
    for msg in messages:
        nm = dict(msg)
        c = nm.get("content")
        if isinstance(c, list):
            new_c: list[Any] = []
            for block in c:
                if isinstance(block, dict) and block.get("type") == "image":
                    im = block.get("image")
                    if isinstance(im, str):
                        pp = Path(im).expanduser()
                        if not pp.is_file():
                            raise FileNotFoundError(f"图像文件不存在: {pp}")
                        new_c.append({**block, "image": Image.open(pp).convert("RGB")})
                    else:
                        new_c.append(dict(block))
                else:
                    new_c.append(copy.deepcopy(block) if isinstance(block, dict) else block)
            nm["content"] = new_c
        else:
            nm["content"] = copy.deepcopy(c)
        out.append(nm)
    return out

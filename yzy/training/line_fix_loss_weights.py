"""line_fix assistant 文本的分段 loss 权重（阶段 B）。"""

from __future__ import annotations

import re
from typing import Any

from transformers import PreTrainedTokenizerBase

from .line_fix_metrics import assistant_text_from_messages

# 默认与 LOSS_AND_METRICS_DISCUSSION 一致
DEFAULT_WEIGHTS: dict[str, float] = {
    "type": 1.25,
    "line_num": 2.5,
    "line_fix": 1.0,
    "other": 1.0,
}

_TYPE_LINE_RE = re.compile(r"^type:\s*.+$", re.MULTILINE)
_FIX_LINE_RE = re.compile(r"^(\d+)\|(.*)$", re.MULTILINE)


def _category_at_offset(spans: list[tuple[int, int, str]], char_i: int) -> str:
    hit = "other"
    hit_len = -1
    for start, end, cat in spans:
        if start <= char_i < end and (end - start) > hit_len:
            hit = cat
            hit_len = end - start
    return hit


def char_spans_line_fix(assistant_text: str) -> list[tuple[int, int, str]]:
    """在 assistant 纯文本上标注 type / line_num / line_fix 字符区间。"""
    text = str(assistant_text)
    spans: list[tuple[int, int, str]] = []
    for m in _TYPE_LINE_RE.finditer(text):
        spans.append((m.start(), m.end(), "type"))
    for m in _FIX_LINE_RE.finditer(text):
        spans.append((m.start(1), m.end(1), "line_num"))
        spans.append((m.start(2), m.end(2), "line_fix"))
    if not spans and text.strip():
        spans.append((0, len(text), "other"))
    return spans


def token_weights_for_assistant_text(
    tokenizer: PreTrainedTokenizerBase,
    assistant_text: str,
    *,
    weights: dict[str, float] | None = None,
) -> list[float]:
    wmap = {**DEFAULT_WEIGHTS, **(weights or {})}
    spans = char_spans_line_fix(assistant_text)
    enc = tokenizer(
        assistant_text,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    out: list[float] = []
    for _tid, (s, e) in zip(enc["input_ids"], enc["offset_mapping"]):
        if s == e == 0:
            out.append(float(wmap.get("other", 1.0)))
            continue
        cat = _category_at_offset(spans, int(s))
        out.append(float(wmap.get(cat, wmap.get("other", 1.0))))
    return out


def build_loss_weights_row(
    *,
    labels_row: Any,
    prefix_len: int,
    assistant_text: str,
    tokenizer: PreTrainedTokenizerBase,
    weights: dict[str, float] | None = None,
) -> Any:
    """构造与 input_ids 等长的 loss_weights（prompt/ pad 为 0）。"""
    import torch

    seq_len = int(labels_row.shape[-1])
    w = torch.zeros(seq_len, dtype=torch.float32)
    asst_w = token_weights_for_assistant_text(tokenizer, assistant_text, weights=weights)
    asst_ids = tokenizer(assistant_text, add_special_tokens=False)["input_ids"]
    n_asst = len(asst_ids)
    if n_asst == 0:
        return w

    valid_idx = [j for j in range(seq_len) if int(labels_row[j].item()) != -100]
    if len(valid_idx) < n_asst:
        # 对齐失败：assistant 区仍给默认 1.0
        for j in valid_idx:
            w[j] = float(DEFAULT_WEIGHTS.get("other", 1.0))
        return w

    tail = valid_idx[-n_asst:]
    for j, aw in zip(tail, asst_w[: len(tail)]):
        w[j] = float(aw)
    # prefix 区保持 0（不参与加权 loss 分母）
    return w


def assistant_text_from_sample_msgs(msgs2: list[dict[str, Any]]) -> str:
    return assistant_text_from_messages(msgs2)

"""B3 repair assistant XML 的分段 loss 权重。"""

from __future__ import annotations

import re
from typing import Any

from transformers import PreTrainedTokenizerBase

DEFAULT_WEIGHTS: dict[str, float] = {
    "property": 1.0,
    "old_value": 1.0,
    "new_value": 1.0,
    "other": 1.0,
}

_PROPERTY_RE = re.compile(
    r"<property>\s*([^<]*?)\s*</property>",
    re.IGNORECASE | re.DOTALL,
)
_OLD_VALUE_RE = re.compile(
    r"<old_value>\s*([^<]*?)\s*</old_value>",
    re.IGNORECASE | re.DOTALL,
)
_NEW_VALUE_RE = re.compile(
    r"<new_value>\s*([^<]*?)\s*</new_value>",
    re.IGNORECASE | re.DOTALL,
)


def _category_at_offset(spans: list[tuple[int, int, str]], char_i: int) -> str:
    hit = "other"
    hit_len = -1
    for start, end, cat in spans:
        if start <= char_i < end and (end - start) > hit_len:
            hit = cat
            hit_len = end - start
    return hit


def char_spans_b3_repair(assistant_text: str) -> list[tuple[int, int, str]]:
    text = str(assistant_text)
    spans: list[tuple[int, int, str]] = []
    for m in _PROPERTY_RE.finditer(text):
        spans.append((m.start(1), m.end(1), "property"))
    for m in _OLD_VALUE_RE.finditer(text):
        spans.append((m.start(1), m.end(1), "old_value"))
    for m in _NEW_VALUE_RE.finditer(text):
        spans.append((m.start(1), m.end(1), "new_value"))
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
    spans = char_spans_b3_repair(assistant_text)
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
        for j in valid_idx:
            w[j] = float(DEFAULT_WEIGHTS.get("other", 1.0))
        return w

    tail = valid_idx[-n_asst:]
    for j, aw in zip(tail, asst_w[: len(tail)]):
        w[j] = float(aw)
    return w

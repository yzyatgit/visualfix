"""B2 ``target-colour`` 词表约束解码（仅允许 colour-map 键 + ``none``）。"""

from __future__ import annotations

import json
import re
from typing import Any

import torch
from transformers.generation.logits_process import LogitsProcessor

_TARGET_OPEN_RE = re.compile(r"<target-colour>\s*", re.IGNORECASE)
_TARGET_VALUE_RE = re.compile(r"<target-colour>\s*([^<]*)", re.IGNORECASE | re.DOTALL)


def colour_vocab_from_map(colour_map: Any) -> list[str]:
    """从 parquet ``colour-map`` 构造允许的颜色词表（小写、去重），始终含 ``none``。"""
    out = {"none"}
    if colour_map is None:
        return sorted(out)
    raw = colour_map
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return sorted(out)
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            return sorted(out)
    if isinstance(raw, dict):
        for k in raw.keys():
            if k is not None and str(k).strip():
                out.add(str(k).strip().lower())
    return sorted(out)


def _target_colour_partial(decoded_text: str) -> str | None:
    """若生成已进入 ``<target-colour>`` 值区且尚未闭合，返回当前 partial；否则 ``None``。"""
    text = str(decoded_text)
    if not _TARGET_OPEN_RE.search(text):
        return None
    if "</target-colour>" in text.lower():
        return None
    m = _TARGET_VALUE_RE.search(text)
    if not m:
        return None
    return m.group(1).strip().lower()


def _token_starts(tokenizer: Any, piece: str) -> list[int]:
    if not piece:
        return []
    ids = tokenizer.encode(piece, add_special_tokens=False)
    return [int(ids[0])] if ids else []


def _closing_token_candidates(tokenizer: Any) -> list[int]:
    cands: set[int] = set()
    for s in ("</", "</target-colour>", " </target-colour>", "\n</target-colour>"):
        cands.update(_token_starts(tokenizer, s))
    return sorted(cands)


def allowed_next_token_ids(
    tokenizer: Any,
    partial: str,
    allowed_colours: list[str],
) -> list[int]:
    """``partial`` 为 ``<target-colour>`` 内已生成文本（小写）。"""
    allowed = [c.lower() for c in allowed_colours]
    p = partial.lower()
    cands: set[int] = set()

    if p in allowed:
        cands.update(_closing_token_candidates(tokenizer))

    matched = False
    for colour in allowed:
        if not colour.startswith(p):
            continue
        matched = True
        rest = colour[len(p) :]
        if rest:
            cands.update(_token_starts(tokenizer, rest))

    if not matched and p:
        for colour in allowed:
            cands.update(_token_starts(tokenizer, colour))

    if not cands:
        for colour in allowed:
            cands.update(_token_starts(tokenizer, colour))

    return sorted(cands)


class TargetColourConstraintLogitsProcessor(LogitsProcessor):
    """仅在 ``<target-colour>`` 值区内 mask logits；区外不改动。"""

    def __init__(self, tokenizer: Any, allowed_colours: list[str]) -> None:
        self.tokenizer = tokenizer
        self.allowed_colours = [c.lower() for c in allowed_colours]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        text = self.tokenizer.decode(input_ids[0], skip_special_tokens=False)
        partial = _target_colour_partial(text)
        if partial is None:
            return scores
        allowed_ids = allowed_next_token_ids(self.tokenizer, partial, self.allowed_colours)
        if not allowed_ids:
            return scores
        mask = torch.full_like(scores, float("-inf"))
        for tid in allowed_ids:
            if 0 <= tid < scores.shape[-1]:
                mask[:, tid] = scores[:, tid]
        return mask


def generate_b2_localization(
    model: Any,
    *,
    inputs: dict[str, Any],
    processor: Any,
    max_new_tokens: int,
    colour_map: Any = None,
    constrain_target_colour: bool = False,
) -> torch.LongTensor:
    """封装 ``generate``；可选启用 ``target-colour`` 词表约束。"""
    gen_kw: dict[str, Any] = dict(
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
    )
    if constrain_target_colour:
        vocab = colour_vocab_from_map(colour_map)
        if vocab:
            gen_kw["logits_processor"] = [
                TargetColourConstraintLogitsProcessor(processor.tokenizer, vocab)
            ]
    return model.generate(**inputs, **gen_kw)

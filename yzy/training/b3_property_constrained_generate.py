"""B3 ``<property>`` 词表约束解码（仅允许 ``candidates`` 中的属性名）。"""

from __future__ import annotations

import re
from typing import Any

import torch
from transformers.generation.logits_process import LogitsProcessor

from ..data.parquet_b3_repair import candidates_list

_PROPERTY_OPEN_RE = re.compile(r"<property>\s*", re.IGNORECASE)
_PROPERTY_VALUE_RE = re.compile(r"<property>\s*([^<]*)", re.IGNORECASE | re.DOTALL)


def property_vocab_from_candidates(candidates: Any) -> list[str]:
    items = candidates_list(candidates)
    return sorted({x.lower() for x in items if x})


def _property_partial(decoded_text: str) -> str | None:
    text = str(decoded_text)
    if not _PROPERTY_OPEN_RE.search(text):
        return None
    if "</property>" in text.lower():
        return None
    m = _PROPERTY_VALUE_RE.search(text)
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
    for s in ("</", "</property>", " </property>", "\n</property>"):
        cands.update(_token_starts(tokenizer, s))
    return sorted(cands)


def allowed_next_token_ids(
    tokenizer: Any,
    partial: str,
    allowed_properties: list[str],
) -> list[int]:
    allowed = [p.lower() for p in allowed_properties]
    p = partial.lower()
    cands: set[int] = set()

    if p in allowed:
        cands.update(_closing_token_candidates(tokenizer))

    matched = False
    for prop in allowed:
        if not prop.startswith(p):
            continue
        matched = True
        rest = prop[len(p) :]
        if rest:
            cands.update(_token_starts(tokenizer, rest))

    if not matched and p:
        for prop in allowed:
            cands.update(_token_starts(tokenizer, prop))

    if not cands:
        for prop in allowed:
            cands.update(_token_starts(tokenizer, prop))

    return sorted(cands)


class PropertyConstraintLogitsProcessor(LogitsProcessor):
    """仅在 ``<property>`` 值区内 mask logits。"""

    def __init__(self, tokenizer: Any, allowed_properties: list[str]) -> None:
        self.tokenizer = tokenizer
        self.allowed_properties = [p.lower() for p in allowed_properties]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        text = self.tokenizer.decode(input_ids[0], skip_special_tokens=False)
        partial = _property_partial(text)
        if partial is None:
            return scores
        allowed_ids = allowed_next_token_ids(self.tokenizer, partial, self.allowed_properties)
        if not allowed_ids:
            return scores
        mask = torch.full_like(scores, float("-inf"))
        for tid in allowed_ids:
            if 0 <= tid < scores.shape[-1]:
                mask[:, tid] = scores[:, tid]
        return mask


def generate_b3_repair(
    model: Any,
    *,
    inputs: dict[str, Any],
    processor: Any,
    max_new_tokens: int,
    candidates: Any = None,
    constrain_property: bool = False,
) -> torch.LongTensor:
    gen_kw: dict[str, Any] = dict(
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
    )
    if constrain_property:
        vocab = property_vocab_from_candidates(candidates)
        if vocab:
            gen_kw["logits_processor"] = [
                PropertyConstraintLogitsProcessor(processor.tokenizer, vocab)
            ]
    return model.generate(**inputs, **gen_kw)

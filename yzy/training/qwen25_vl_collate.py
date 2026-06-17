from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from typing import Any

import torch
from transformers import AutoProcessor

from .qwen_vl_messages import inject_images_into_messages, resolve_message_images_inplace

logger = logging.getLogger(__name__)


def _gather_image_token_ids(processor: AutoProcessor) -> list[int]:
    tok = processor.tokenizer
    ids: set[int] = set()
    for t in list(getattr(tok, "additional_special_tokens", None) or []):
        if not isinstance(t, str):
            continue
        if any(k in t for k in ("image", "vision", "IMAGE", "Vision")):
            try:
                ids.add(int(tok.convert_tokens_to_ids(t)))
            except Exception:
                pass
    cfg = getattr(processor, "image_processor", None)
    if cfg is not None:
        for name in ("image_token_id", "video_token_id"):
            v = getattr(cfg, name, None)
            if isinstance(v, int) and v >= 0:
                ids.add(v)
    m = getattr(getattr(processor, "tokenizer", None), "special_tokens_map", None) or {}
    for k in ("image_token", "boi_token", "eoi_token"):
        t = m.get(k)
        if isinstance(t, str):
            try:
                ids.add(int(tok.convert_tokens_to_ids(t)))
            except Exception:
                pass
    return sorted(x for x in ids if x is not None and x >= 0)


def _build_msgs2(ex: dict[str, Any]) -> list[dict[str, Any]]:
    msgs = ex.get("messages")
    if not isinstance(msgs, list):
        raise ValueError("每条样本必须包含 list 类型的 messages")
    paths = ex.get("images") or []
    if not isinstance(paths, list):
        raise ValueError("images 若存在必须是字符串路径列表")
    if paths:
        return inject_images_into_messages(msgs, [str(p) for p in paths])
    return resolve_message_images_inplace(msgs)


def _extract_pil_list(msgs2: list[dict[str, Any]]) -> list[Any]:
    pil_list: list[Any] = []
    for m in msgs2:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for block in c:
            if isinstance(block, dict) and block.get("type") == "image":
                im = block.get("image")
                if im is not None:
                    pil_list.append(im)
    return pil_list


def _assert_last_assistant(msgs2: list[dict[str, Any]]) -> None:
    if not msgs2 or msgs2[-1].get("role") != "assistant":
        raise ValueError("每条样本的最后一条消息必须是 role=assistant（用于 assistant-only loss）。")
    c = msgs2[-1].get("content")
    if isinstance(c, str):
        if not c.strip():
            raise ValueError("assistant 的文本内容不能为空。")
    elif isinstance(c, list):
        texts = [b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"]
        if not any(str(t).strip() for t in texts):
            raise ValueError("assistant 的多模态 content 中必须包含非空 text。")
    else:
        raise TypeError("assistant content 必须是 str 或 list[dict]。")


def _blank_last_assistant(msgs2: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(msgs2)
    if out[-1].get("role") != "assistant":
        return out
    c = out[-1].get("content")
    if isinstance(c, str):
        out[-1]["content"] = ""
    elif isinstance(c, list):
        for block in c:
            if isinstance(block, dict) and block.get("type") == "text":
                block["text"] = ""
    else:
        raise TypeError("assistant content 类型不支持")
    return out


def _prefix_len_assistant_only(processor: AutoProcessor, msgs2: list[dict[str, Any]], pil_list: list[Any]) -> int:
    """用“清空 assistant 文本前后两次编码”的最长公共前缀长度，近似 prompt 边界（适配多模态）。"""
    msgs_pre = _blank_last_assistant(msgs2)
    t_pre = processor.apply_chat_template(
        msgs_pre,
        tokenize=False,
        add_generation_prompt=False,
    )
    t_full = processor.apply_chat_template(
        msgs2,
        tokenize=False,
        add_generation_prompt=False,
    )
    if not isinstance(t_pre, str) or not isinstance(t_full, str):
        raise TypeError("apply_chat_template 返回非字符串。")
    t_pre = t_pre.strip()
    t_full = t_full.strip()

    e_pre = processor(text=[t_pre], images=[pil_list], return_tensors="pt", padding=False)
    e_full = processor(text=[t_full], images=[pil_list], return_tensors="pt", padding=False)
    a = e_pre["input_ids"][0].tolist()
    b = e_full["input_ids"][0].tolist()
    L = 0
    for i in range(min(len(a), len(b))):
        if a[i] == b[i]:
            L += 1
        else:
            break
    if L == 0:
        logger.warning("assistant-only 前缀长度为 0：将回退为不在 token 级别屏蔽 prompt（仍屏蔽 pad/图像占位）。")
    if L == len(b):
        logger.warning("assistant-only 前缀长度等于全长：assistant 可能为空或模板未变化。")
    return int(L)


def _mask_labels(
    labels: Any,
    *,
    pad_id: int,
    image_toks: list[int],
    prefix_len: int | None,
) -> Any:
    labels = labels.clone()
    labels[labels == pad_id] = -100
    for tid in image_toks:
        labels[labels == tid] = -100
    labels[labels == 262144] = -100
    if prefix_len is not None and prefix_len > 0:
        labels[:, :prefix_len] = -100
    return labels


def make_qwen25_vl_collate_fn(
    processor: AutoProcessor,
    *,
    loss_mode: str = "assistant_only",
    max_seq_length: int | None = None,
    line_fix_weighted_loss: bool = False,
    line_fix_loss_weights: dict[str, float] | None = None,
    b2_weighted_loss: bool = False,
    b2_loss_weights: dict[str, float] | None = None,
    b3_weighted_loss: bool = False,
    b3_loss_weights: dict[str, float] | None = None,
) -> Callable[..., dict[str, Any]]:
    image_toks = _gather_image_token_ids(processor)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pad_id = int(pad_id)
    loss_mode = str(loss_mode or "assistant_only").lower()

    def collate_fn(features: list[dict[str, Any]]) -> dict[str, Any]:
        if loss_mode in {"assistant_only", "assistant"}:
            texts: list[str] = []
            images: list[list[Any]] = []
            prefix_lens: list[int] = []
            for ex in features:
                msgs2 = _build_msgs2(ex)
                _assert_last_assistant(msgs2)
                pil_list = _extract_pil_list(msgs2)
                text_full = processor.apply_chat_template(
                    msgs2,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                if not isinstance(text_full, str):
                    raise TypeError("apply_chat_template 返回非字符串。")
                texts.append(text_full.strip())
                images.append(pil_list)
                prefix_lens.append(_prefix_len_assistant_only(processor, msgs2, pil_list))

            batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
            if max_seq_length is not None and batch["input_ids"].shape[1] > int(max_seq_length):
                raise ValueError(
                    "[seq_budget] NOT CUDA OOM: batch sequence exceeds max_seq_length for VRAM/token budget. "
                    f"input_ids length={batch['input_ids'].shape[1]} > max_seq_length={max_seq_length}. "
                    "Lower image_max_pixels and/or truncate_*_html_chars, or raise max_seq_length if GPU memory allows."
                )
            labels = _mask_labels(
                batch["input_ids"],
                pad_id=pad_id,
                image_toks=image_toks,
                prefix_len=None,
            )
            for i, L in enumerate(prefix_lens):
                if L and L < labels.shape[1]:
                    labels[i, :L] = -100
            batch["labels"] = labels

            if line_fix_weighted_loss or b2_weighted_loss or b3_weighted_loss:
                weight_rows = []
                for ex, L in zip(features, prefix_lens):
                    msgs2 = _build_msgs2(ex)
                    if line_fix_weighted_loss:
                        from .line_fix_loss_weights import (
                            assistant_text_from_sample_msgs,
                            build_loss_weights_row as build_line_fix_weights_row,
                        )

                        asst = assistant_text_from_sample_msgs(msgs2)
                        weight_rows.append(
                            build_line_fix_weights_row(
                                labels_row=labels[len(weight_rows)],
                                prefix_len=L,
                                assistant_text=asst,
                                tokenizer=tok,
                                weights=line_fix_loss_weights,
                            )
                        )
                    elif b2_weighted_loss:
                        from .line_fix_metrics import assistant_text_from_messages
                        from .b2_loss_weights import build_loss_weights_row as build_b2_weights_row

                        asst = assistant_text_from_messages(msgs2)
                        weight_rows.append(
                            build_b2_weights_row(
                                labels_row=labels[len(weight_rows)],
                                prefix_len=L,
                                assistant_text=asst,
                                tokenizer=tok,
                                weights=b2_loss_weights,
                            )
                        )
                    else:
                        from .line_fix_metrics import assistant_text_from_messages
                        from .b3_loss_weights import build_loss_weights_row as build_b3_weights_row

                        asst = assistant_text_from_messages(msgs2)
                        weight_rows.append(
                            build_b3_weights_row(
                                labels_row=labels[len(weight_rows)],
                                prefix_len=L,
                                assistant_text=asst,
                                tokenizer=tok,
                                weights=b3_loss_weights,
                            )
                        )
                batch["loss_weights"] = torch.stack(weight_rows, dim=0)

            return batch

        if loss_mode in {"full", "lm"}:
            texts: list[str] = []
            images: list[list[Any]] = []
            for ex in features:
                msgs2 = _build_msgs2(ex)
                pil_list = _extract_pil_list(msgs2)
                txt = processor.apply_chat_template(
                    msgs2,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                if not isinstance(txt, str):
                    raise TypeError("apply_chat_template 返回非字符串。")
                texts.append(txt.strip())
                images.append(pil_list)

            batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
            if max_seq_length is not None and batch["input_ids"].shape[1] > int(max_seq_length):
                raise ValueError(
                    "[seq_budget] NOT CUDA OOM: batch sequence exceeds max_seq_length for VRAM/token budget. "
                    f"input_ids length={batch['input_ids'].shape[1]} > max_seq_length={max_seq_length}. "
                    "Lower image_max_pixels and/or truncate_*_html_chars, or raise max_seq_length if GPU memory allows."
                )
            batch["labels"] = _mask_labels(
                batch["input_ids"],
                pad_id=pad_id,
                image_toks=image_toks,
                prefix_len=None,
            )
            return batch

        raise ValueError(f"未知 loss_mode: {loss_mode}（支持 assistant_only / full）")

    return collate_fn

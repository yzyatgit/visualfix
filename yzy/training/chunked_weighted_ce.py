"""在 TRL chunked_nll 之上支持 per-token loss_weights（阶段 B）。"""

from __future__ import annotations

import types
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F
from packaging.version import Version
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils import is_peft_available

_CHUNK_SIZE = 256


@dataclass
class _ChunkedWeightedOutput(CausalLMOutputWithPast):
    num_correct_tokens: torch.Tensor | None = None
    entropy_sum: torch.Tensor | None = None
    num_valid_tokens: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None


def _chunk_weighted(
    h: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    lbl: torch.Tensor,
    token_w: torch.Tensor,
    logit_scale: float,
    final_logit_softcapping: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = h.float() @ w.float().t()
    if b is not None:
        logits = logits + b.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits / final_logit_softcapping)
    log_p = F.log_softmax(logits, dim=-1)
    nll = F.nll_loss(log_p, lbl, reduction="none")
    tw = token_w.to(dtype=nll.dtype)
    chunk_loss = (nll * tw).sum()
    chunk_correct = ((logits.argmax(dim=-1) == lbl).float() * tw).sum()
    ent = (-(log_p.exp() * log_p)).sum(dim=-1)
    chunk_entropy = (ent * tw).sum()
    return chunk_loss, chunk_correct, chunk_entropy


def _chunked_ce_weighted(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    chunk_size: int,
    *,
    labels: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    token_weights: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    logit_scale: float = 1.0,
    final_logit_softcapping: float | None = None,
    lm_head_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if labels is None and shift_labels is None:
        raise ValueError("labels or shift_labels required")

    if shift_labels is not None:
        hidden = hidden_states.reshape(-1, hidden_states.size(-1))
        labels = shift_labels.reshape(-1)
        flat_w = token_weights.reshape(-1) if token_weights is not None else None
    else:
        hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
        labels = labels[..., 1:].reshape(-1)
        flat_w = token_weights[..., 1:].reshape(-1) if token_weights is not None else None

    valid = labels != -100
    hidden = hidden[valid]
    labels = labels[valid]
    if flat_w is not None:
        flat_w = flat_w[valid].to(hidden.device)
    else:
        flat_w = torch.ones(hidden.size(0), device=hidden.device, dtype=torch.float32)

    n_valid = hidden.size(0)
    n_valid_tensor = torch.tensor(n_valid, device=hidden.device, dtype=torch.long)
    if n_valid == 0:
        loss = (hidden_states.float().sum() + lm_head_weight.float().sum()) * 0.0
        if lm_head_bias is not None:
            loss = loss + lm_head_bias.float().sum() * 0.0
        z = hidden.new_zeros(())
        return loss, z, z, n_valid_tensor

    loss = hidden.new_zeros((), dtype=torch.float32)
    correct = hidden.new_zeros((), dtype=torch.float32)
    entropy_sum = hidden.new_zeros((), dtype=torch.float32)
    weight_sum = hidden.new_zeros((), dtype=torch.float32)

    for start in range(0, n_valid, chunk_size):
        end = start + chunk_size
        chunk_loss, chunk_correct, chunk_entropy = torch.utils.checkpoint.checkpoint(
            _chunk_weighted,
            hidden[start:end],
            lm_head_weight,
            lm_head_bias,
            labels[start:end],
            flat_w[start:end],
            logit_scale,
            final_logit_softcapping,
            use_reentrant=False,
        )
        loss = loss + chunk_loss
        correct = correct + chunk_correct
        entropy_sum = entropy_sum + chunk_entropy
        weight_sum = weight_sum + flat_w[start:end].sum()

    loss = loss / weight_sum.clamp(min=1e-8)
    return loss, correct, entropy_sum, n_valid_tensor


def _extract_original_forward(forward_fn: Callable[..., Any]) -> Callable[..., Any]:
    """从 TRL ``_chunked_ce_forward`` 或本模块 ``_weighted_forward`` 取出 HF 原始 forward。"""
    fn = forward_fn
    if getattr(fn, "__name__", "") == "_weighted_forward" and fn.__closure__:
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            if name == "trl_forward":
                fn = cell.cell_contents
                break
    if getattr(fn, "__name__", "") == "_chunked_ce_forward" and fn.__closure__:
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            if name == "original_forward":
                return cell.cell_contents
    raise ValueError(f"无法从 {forward_fn!r} 解析 original_forward")


def resolve_hf_forward(model: torch.nn.Module) -> Callable[..., Any]:
    """供 strict eval / generate 使用的未 patch HF forward（已绑定到内层基座）。"""
    target = _training_model_root(model)
    cached = getattr(target, "_yzy_hf_forward", None)
    if cached is not None:
        return cached
    hf = _extract_original_forward(target.forward)
    target._yzy_hf_forward = hf
    return hf


@contextmanager
def hf_forward_for_generation(model: torch.nn.Module):
    """临时将内层 ``forward`` 换为 HF 原版，避免 chunked/加权路径破坏 ``generate`` KV cache。"""
    target = _training_model_root(model)
    hf = resolve_hf_forward(model)
    patched = target.forward
    target.forward = hf
    try:
        yield
    finally:
        target.forward = patched


def _training_model_root(model: torch.nn.Module) -> torch.nn.Module:
    """与 TRL chunked_nll 一致：PEFT 时 patch 内层基座，避免 PeftModel.base_model 走完整 CausalLM。"""
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def _decoder_module(model: torch.nn.Module, *, is_vlm: bool) -> torch.nn.Module:
    import transformers

    if is_vlm:
        return model.model
    if Version(transformers.__version__) < Version("5.0.0"):
        return model.model
    return model.base_model


def _hidden_states_from_decoder_output(outputs: Any) -> torch.Tensor:
    if getattr(outputs, "last_hidden_state", None) is not None:
        return outputs.last_hidden_state
    if getattr(outputs, "hidden_states", None):
        return outputs.hidden_states[-1]
    if isinstance(outputs, (tuple, list)) and outputs:
        return outputs[0]
    raise AttributeError(f"decoder 输出无法解析 hidden states: {type(outputs)}")


def apply_weighted_chunked_ce_patch(model: torch.nn.Module, *, is_vlm: bool = True) -> None:
    """在 TRL 已 patch 的 forward 之上，当传入 `loss_weights` 时走加权 chunked CE。"""
    import transformers
    from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

    target = _training_model_root(model)
    trl_forward = target.forward
    if not hasattr(target, "_yzy_hf_forward"):
        target._yzy_hf_forward = _extract_original_forward(trl_forward)
    text_config = model.config.text_config if is_vlm else model.config
    final_logit_softcapping = getattr(text_config, "final_logit_softcapping", None)
    logit_scale = getattr(text_config, "logit_scale", 1.0)

    def _weighted_forward(
        self: torch.nn.Module,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        loss_weights: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | int | None = None,
        shift_labels: torch.Tensor | None = None,
        output_router_logits: bool | None = None,
        **kwargs: Any,
    ) -> _ChunkedWeightedOutput | Any:
        # generate / 无 label 推理：必须走 HF 原版 forward（chunked 路径会破坏 KV cache）
        if loss_weights is None and labels is None and shift_labels is None:
            hf_fwd = self._yzy_hf_forward
            infer_kw = dict(kwargs)
            infer_kw.pop("loss_weights", None)
            infer_kw.pop("num_items_in_batch", None)
            if output_router_logits is not None:
                infer_kw["output_router_logits"] = output_router_logits
            return hf_fwd(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **infer_kw,
            )

        if loss_weights is None:
            return trl_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                num_items_in_batch=num_items_in_batch,
                shift_labels=shift_labels,
                output_router_logits=output_router_logits,
                **kwargs,
            )

        if labels is None and shift_labels is None:
            return trl_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                num_items_in_batch=num_items_in_batch,
                shift_labels=shift_labels,
                output_router_logits=output_router_logits,
                **kwargs,
            )

        if output_router_logits is None:
            output_router_logits = getattr(text_config, "output_router_logits", False)

        kwargs.pop("use_cache", None)
        decoder_kwargs: dict[str, Any] = {}
        if output_router_logits:
            decoder_kwargs["output_router_logits"] = True

        decoder = _decoder_module(self, is_vlm=is_vlm)
        decoder_kwargs_in = dict(kwargs)
        decoder_kwargs_in.pop("labels", None)
        decoder_kwargs_in.pop("loss_weights", None)

        outputs: BaseModelOutputWithPast = decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            **decoder_kwargs,
            **decoder_kwargs_in,
        )
        hidden_states = _hidden_states_from_decoder_output(outputs)

        loss, num_correct, entropy_sum, num_valid = _chunked_ce_weighted(
            hidden_states,
            self.lm_head.weight,
            _CHUNK_SIZE,
            labels=labels,
            shift_labels=shift_labels,
            token_weights=loss_weights,
            num_items_in_batch=num_items_in_batch,
            logit_scale=logit_scale,
            final_logit_softcapping=final_logit_softcapping,
            lm_head_bias=self.lm_head.bias,
        )

        aux_loss = None
        if output_router_logits:
            if Version(transformers.__version__) < Version("5.0.0") and not is_vlm:
                num_experts = self.num_experts
                num_experts_per_tok = self.num_experts_per_tok
                router_aux_loss_coef = self.router_aux_loss_coef
            else:
                num_experts = text_config.num_experts
                num_experts_per_tok = text_config.num_experts_per_tok
                router_aux_loss_coef = text_config.router_aux_loss_coef
            aux_loss = load_balancing_loss_func(
                outputs.router_logits, num_experts, num_experts_per_tok, attention_mask
            )
            loss = loss + router_aux_loss_coef * aux_loss.to(loss.device)

        return _ChunkedWeightedOutput(
            loss=loss,
            logits=None,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            num_correct_tokens=num_correct,
            entropy_sum=entropy_sum,
            num_valid_tokens=num_valid,
            aux_loss=aux_loss,
        )

    target.forward = types.MethodType(_weighted_forward, target)

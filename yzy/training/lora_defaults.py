from __future__ import annotations

from typing import Any

from peft import LoraConfig


def default_target_modules_vl_text_tower() -> list[str]:
    """LoRA 目标模块（偏 LLM 侧，适合以文本对话为主的 JSONL）。"""
    return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_lora_config(cfg: dict[str, Any]) -> LoraConfig:
    tm = list(cfg.get("target_modules") or default_target_modules_vl_text_tower())
    extra = cfg.get("lora_extra_target_modules")
    if isinstance(extra, list) and extra:
        tm = list(dict.fromkeys(tm + [str(x) for x in extra]))
    return LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias=str(cfg.get("lora_bias", "none")),
        task_type=str(cfg.get("lora_task_type", "CAUSAL_LM")),
        target_modules=tm,
    )

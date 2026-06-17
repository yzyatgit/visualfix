"""Process-wide VLM pool for yx_ablation batch inference (no subprocess reload)."""

from __future__ import annotations

import json
import os
import sys
import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

_REPO = Path("/root")
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_POOL: dict[str, "LoadedVLM"] = {}
_LOCK = threading.Lock()


@dataclass(frozen=True)
class LoadedVLM:
    base_model: str
    adapter: str
    model: Any
    processor: Any
    image_max_pixels: int


def use_model_pool() -> bool:
    return os.environ.get("VISUALFIX_USE_MODEL_POOL", "1").strip().lower() not in {"0", "false", "no"}


def pool_size() -> int:
    return len(_POOL)


def _cache_key(base_model: str, adapter: str) -> str:
    return f"{Path(base_model).resolve()}::{Path(adapter).resolve()}"


def get_vlm(*, base_model: str, adapter: str, image_max_pixels: int = 262144) -> LoadedVLM:
    key = _cache_key(base_model, adapter)
    with _LOCK:
        hit = _POOL.get(key)
        if hit is not None:
            return hit
        loaded = _load_vlm(base_model=base_model, adapter=adapter, image_max_pixels=image_max_pixels)
        _POOL[key] = loaded
        print(f"[model_pool] loaded {Path(adapter).name} (pool_size={len(_POOL)})", flush=True)
        return loaded


def warmup_env_slots() -> list[LoadedVLM]:
    """Preload slot_1/2/3 from VISUALFIX_* env (batch eval startup)."""
    loaded: list[LoadedVLM] = []
    for prefix in ("VISUALFIX_END_TO_END_", "VISUALFIX_LOCATE_", "VISUALFIX_REPAIR_"):
        base = os.environ.get(f"{prefix}BASE_MODEL_PATH") or os.environ.get("VISUALFIX_BASE_MODEL_PATH")
        adp = os.environ.get(f"{prefix}ADAPTER_PATH") or os.environ.get("VISUALFIX_ADAPTER_PATH")
        if not base or not adp:
            continue
        px = int(
            os.environ.get(f"{prefix}IMAGE_MAX_PIXELS")
            or os.environ.get("VISUALFIX_IMAGE_MAX_PIXELS")
            or "262144"
        )
        loaded.append(get_vlm(base_model=base, adapter=adp, image_max_pixels=px))
    return loaded


def _load_vlm(*, base_model: str, adapter: str, image_max_pixels: int) -> LoadedVLM:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    base = str(Path(base_model).resolve())
    adp = str(Path(adapter).resolve())
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base,
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, adp)
    model.eval()
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    if getattr(processor, "image_processor", None) is not None and image_max_pixels:
        processor.image_processor.max_pixels = image_max_pixels
    return LoadedVLM(base_model=base, adapter=adp, model=model, processor=processor, image_max_pixels=image_max_pixels)


def _pil_to_png_bytes(image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def infer_line_fix(
    loaded: LoadedVLM,
    *,
    html_bug: str,
    bug_png: bytes,
    fine_png: bytes,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    from yzy.data.parquet_html_repair import DEFAULT_USER_PROMPT_LINE_FIX, FIX_PLAN_FORMAT_DOC, parse_fix_plan
    from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

    bug_img = Image.open(BytesIO(bug_png)).convert("RGB")
    fine_img = Image.open(BytesIO(fine_png)).convert("RGB")
    user_text = DEFAULT_USER_PROMPT_LINE_FIX.format(format_doc=FIX_PLAN_FORMAT_DOC, html_bug=html_bug)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": bug_img},
                {"type": "image", "image": fine_img},
                {"type": "text", "text": user_text},
            ],
        }
    ]
    messages = resolve_message_images_inplace(messages)
    text = loaded.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [b["image"] for turn in messages for b in turn.get("content", []) if b.get("type") == "image"]
    inputs = loaded.processor(text=[text], images=images, return_tensors="pt", padding=True)
    inputs = {
        k: v.to(loaded.model.device) if hasattr(v, "to") else v
        for k, v in filter_generate_inputs(inputs).items()
    }
    with torch.inference_mode():
        out = loaded.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    pred = loaded.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    parsed = parse_fix_plan(pred)
    return {
        "type": parsed.get("type") or "unknown",
        "line_num": parsed.get("line_num") or 0,
        "line_fix": parsed.get("line_fix") or "",
        "raw_pred": pred,
    }


def infer_b2_localize(
    loaded: LoadedVLM,
    *,
    outline_png: bytes,
    refer_png: bytes,
    colour_map: dict[str, str] | None,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    import torch

    from yzy.data.parquet_b2_localization import parse_localization_xml, row_to_messages_b2_localization
    from yzy.training.b2_colour_constrained_generate import generate_b2_localization
    from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

    messages = row_to_messages_b2_localization(
        image_refer_png=refer_png,
        image_outline_png=outline_png,
        gt_xml="",
        prompt_mode="vision_only_no_type",  # type: ignore[arg-type]
        colour_map=colour_map,
    )[:-1]
    messages = resolve_message_images_inplace(messages)
    text = loaded.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [b["image"] for turn in messages for b in turn.get("content", []) if b.get("type") == "image"]
    inputs = loaded.processor(text=[text], images=images, return_tensors="pt", padding=True)
    inputs = {
        k: v.to(loaded.model.device) if hasattr(v, "to") else v
        for k, v in filter_generate_inputs(inputs).items()
    }
    with torch.inference_mode():
        out = generate_b2_localization(
            loaded.model,
            inputs=inputs,
            processor=loaded.processor,
            max_new_tokens=max_new_tokens,
            colour_map=colour_map,
            constrain_target_colour=True,
        )
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    pred = loaded.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    parsed = parse_localization_xml(pred)
    return {
        "role": "b2_localize",
        "prompt_mode": "vision_only_no_type",
        "raw_pred": pred,
        "target_colour": parsed.get("target_colour"),
        "drill": parsed.get("drill"),
        "parse_ok": parsed.get("parse_ok"),
        "parsed": {k: v for k, v in parsed.items() if k != "parse_ok"},
    }


def infer_b3_repair(
    loaded: LoadedVLM,
    *,
    bug_png: bytes,
    fine_png: bytes,
    css_snippet: str,
    candidates: list[str] | None = None,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    import torch

    from yzy.data.parquet_b3_repair import parse_repair_xml, row_to_messages_b3_repair
    from yzy.training.b3_property_constrained_generate import generate_b3_repair
    from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

    messages = row_to_messages_b3_repair(
        image_bug_png=bug_png,
        image_fine_png=fine_png,
        gt_repair_xml="",
        prompt_mode="vision_only",  # type: ignore[arg-type]
        css_snippet=css_snippet,
    )[:-1]
    messages = resolve_message_images_inplace(messages)
    text = loaded.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [b["image"] for turn in messages for b in turn.get("content", []) if b.get("type") == "image"]
    inputs = loaded.processor(text=[text], images=images, return_tensors="pt", padding=True)
    inputs = {
        k: v.to(loaded.model.device) if hasattr(v, "to") else v
        for k, v in filter_generate_inputs(inputs).items()
    }
    with torch.inference_mode():
        out = generate_b3_repair(
            loaded.model,
            inputs=inputs,
            processor=loaded.processor,
            max_new_tokens=max_new_tokens,
            candidates=candidates,
            constrain_property=True,
        )
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    pred = loaded.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    parsed = parse_repair_xml(pred)
    return {
        "role": "b3_repair",
        "prompt_mode": "vision_only",
        "raw_pred": pred,
        "property": parsed.get("property"),
        "old_value": parsed.get("old_value"),
        "new_value": parsed.get("new_value"),
        "parse_ok": parsed.get("parse_ok"),
    }

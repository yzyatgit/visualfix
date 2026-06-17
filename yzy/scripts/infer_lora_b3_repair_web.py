#!/usr/bin/env python3
"""B3 最小化修复 Web/API 推理：双图 + CSS 片段，JSON 输出。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b3_repair import parse_repair_xml, row_to_messages_b3_repair
from yzy.training.b3_property_constrained_generate import generate_b3_repair
from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

PROMPT_MODE = "vision_only"


def main() -> int:
    p = argparse.ArgumentParser(description="B3 repair web inference")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--adapter", required=True)
    p.add_argument("--image-bug", required=True)
    p.add_argument("--image-fine", required=True)
    p.add_argument("--css-snippet", default="")
    p.add_argument("--candidates", default=None, help="JSON list of allowed CSS properties")
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--image-max-pixels", type=int, default=196608)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    bug_b = Path(args.image_bug).read_bytes()
    fine_b = Path(args.image_fine).read_bytes()
    candidates = json.loads(args.candidates) if args.candidates else None

    messages = row_to_messages_b3_repair(
        image_bug_png=bug_b,
        image_fine_png=fine_b,
        gt_repair_xml="",
        prompt_mode=PROMPT_MODE,  # type: ignore[arg-type]
        css_snippet=args.css_snippet,
    )[:-1]
    messages = resolve_message_images_inplace(messages)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = str(Path(args.base_model).resolve())
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base,
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, str(Path(args.adapter).resolve()))
    model.eval()
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    if getattr(processor, "image_processor", None) is not None and args.image_max_pixels:
        processor.image_processor.max_pixels = args.image_max_pixels

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [b["image"] for turn in messages for b in turn.get("content", []) if b.get("type") == "image"]
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in filter_generate_inputs(inputs).items()}

    with torch.inference_mode():
        out = generate_b3_repair(
            model,
            inputs=inputs,
            processor=processor,
            max_new_tokens=args.max_new_tokens,
            candidates=candidates,
            constrain_property=True,
        )
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    pred = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    parsed = parse_repair_xml(pred)

    payload = {
        "role": "b3_repair",
        "prompt_mode": PROMPT_MODE,
        "raw_pred": pred,
        "property": parsed.get("property"),
        "old_value": parsed.get("old_value"),
        "new_value": parsed.get("new_value"),
        "parse_ok": parsed.get("parse_ok"),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

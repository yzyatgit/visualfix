#!/usr/bin/env python3
"""B2 分层定位 Web/API 推理：双图输入，JSON 输出（供 yx finetuned_adapter 调用）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b2_localization import parse_localization_xml, row_to_messages_b2_localization
from yzy.training.b2_colour_constrained_generate import generate_b2_localization
from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

PROMPT_MODE = "vision_only_no_type"


def main() -> int:
    p = argparse.ArgumentParser(description="B2 localize web inference")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--adapter", required=True)
    p.add_argument("--image-outline", required=True)
    p.add_argument("--image-refer", required=True)
    p.add_argument("--colour-map", default=None, help="JSON dict of colour->selector")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--image-max-pixels", type=int, default=196608)
    p.add_argument("--json", action="store_true", help="Print single JSON line to stdout")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    outline_b = Path(args.image_outline).read_bytes()
    refer_b = Path(args.image_refer).read_bytes()
    colour_map = json.loads(args.colour_map) if args.colour_map else None

    messages = row_to_messages_b2_localization(
        image_refer_png=refer_b,
        image_outline_png=outline_b,
        gt_xml="",
        prompt_mode=PROMPT_MODE,  # type: ignore[arg-type]
        colour_map=colour_map,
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
        out = generate_b2_localization(
            model,
            inputs=inputs,
            processor=processor,
            max_new_tokens=args.max_new_tokens,
            colour_map=colour_map,
            constrain_target_colour=True,
        )
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    pred = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    parsed = parse_localization_xml(pred)

    payload = {
        "role": "b2_localize",
        "prompt_mode": PROMPT_MODE,
        "raw_pred": pred,
        "target_colour": parsed.get("target_colour"),
        "drill": parsed.get("drill"),
        "parse_ok": parsed.get("parse_ok"),
        "parsed": {k: v for k, v in parsed.items() if k != "parse_ok"},
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

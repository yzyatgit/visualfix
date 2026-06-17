#!/usr/bin/env python3
"""Qwen2.5-VL + LoRA adapter 推理（line_fix / 双图 + 错误 HTML）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from PIL import Image

from yzy.data.parquet_html_repair import (
    DEFAULT_USER_PROMPT_LINE_FIX,
    FIX_PLAN_FORMAT_DOC,
    parse_fix_plan,
)


def _build_messages(html_bug: str, image_bug: Path, image_fine: Path, format_doc: str) -> list[dict]:
    user_text = DEFAULT_USER_PROMPT_LINE_FIX.format(
        format_doc=format_doc,
        html_bug=html_bug,
    )
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_bug)},
                {"type": "image", "image": str(image_fine)},
                {"type": "text", "text": user_text},
            ],
        }
    ]


def main() -> int:
    p = argparse.ArgumentParser(description="Qwen2.5-VL LoRA 推理")
    p.add_argument("--base-model", required=True, help="基座模型目录，如 /root/autodl-tmp/yzy/ori_model")
    p.add_argument("--adapter", required=True, help="LoRA adapter 目录（含 adapter_model.safetensors）")
    p.add_argument("--html-bug", required=True, help="错误 HTML 文件路径")
    p.add_argument("--image-bug", required=True, help="有问题的渲染图")
    p.add_argument("--image-fine", required=True, help="正确参考渲染图")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--image-max-pixels", type=int, default=196608)
    p.add_argument("--parse", action="store_true", help="解析输出为 type/line_num/line_fix JSON")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

    base = str(Path(args.base_model).resolve())
    adapter = str(Path(args.adapter).resolve())
    html_bug = Path(args.html_bug).read_text(encoding="utf-8", errors="replace")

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
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    if getattr(processor, "image_processor", None) is not None and args.image_max_pixels:
        processor.image_processor.max_pixels = args.image_max_pixels

    messages = _build_messages(
        html_bug,
        Path(args.image_bug),
        Path(args.image_fine),
        FIX_PLAN_FORMAT_DOC,
    )
    messages = resolve_message_images_inplace(messages)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = []
    for turn in messages:
        for block in turn.get("content", []):
            if block.get("type") == "image":
                images.append(block["image"])

    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    inputs = {
        k: v.to(model.device) if hasattr(v, "to") else v
        for k, v in filter_generate_inputs(inputs).items()
    }

    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)

    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    response = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    print(response.strip())
    if args.parse:
        parsed = parse_fix_plan(response)
        print("\n--- parsed ---")
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

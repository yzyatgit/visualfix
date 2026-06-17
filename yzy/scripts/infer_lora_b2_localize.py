#!/usr/bin/env python3
"""方案 B 模块 2：分层定位推理。

支持 ``--prompt-mode vision_only|full``，便于与方案 A 一样做输入消融对比。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b2_localization import (
    compare_localization,
    iter_b2_parquet_rows,
    parse_localization_xml,
    row_to_messages_b2_localization,
)
from yzy.data.parquet_html_repair import discover_parquet_files


def _load_from_parquet(glob_pat: str, index: int) -> dict[str, Any]:
    files = discover_parquet_files(glob_pat)
    for i, row in enumerate(iter_b2_parquet_rows(files)):
        if i == index:
            return row
    raise IndexError(f"index {index} not found in {glob_pat}")


def main() -> int:
    p = argparse.ArgumentParser(description="B2 分层定位 LoRA 推理")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--adapter", required=True)
    p.add_argument("--image-outline", help="带 outline 的缺陷裁图")
    p.add_argument("--image-refer", help="参考裁图")
    p.add_argument("--from-parquet", help="从 parquet glob 取样本（与 --sample-index 联用）")
    p.add_argument("--sample-index", type=int, default=0)
    p.add_argument(
        "--prompt-mode",
        choices=["vision_only", "full"],
        default="vision_only",
    )
    p.add_argument("--depth", type=int, default=None)
    p.add_argument("--parent-selector", default=None)
    p.add_argument("--colour-map", default=None, help="JSON 字符串")
    p.add_argument("--gold-xml", default=None, help="可选 gold，用于对比 strict")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--image-max-pixels", type=int, default=196608)
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

    if args.from_parquet:
        row = _load_from_parquet(args.from_parquet, args.sample_index)
        outline_b = row["image_outline"]
        refer_b = row["image_refer"]
        gold = row["gt_xml"]
        depth = row.get("depth")
        parent_selector = row.get("parent_selector")
        colour_map = row.get("colour_map")
    else:
        if not args.image_outline or not args.image_refer:
            p.error("需 --image-outline + --image-refer，或 --from-parquet")
        outline_b = Path(args.image_outline).read_bytes()
        refer_b = Path(args.image_refer).read_bytes()
        gold = args.gold_xml
        depth = args.depth
        parent_selector = args.parent_selector
        colour_map = args.colour_map
        if isinstance(colour_map, str) and colour_map.strip():
            try:
                colour_map = json.loads(colour_map)
            except json.JSONDecodeError:
                pass

    messages = row_to_messages_b2_localization(
        image_refer_png=refer_b,
        image_outline_png=outline_b,
        gt_xml="",
        prompt_mode=args.prompt_mode,  # type: ignore[arg-type]
        depth=depth,
        parent_selector=parent_selector,
        colour_map=colour_map,
    )
    messages = messages[:-1]  # 仅 user 轮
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
    pred = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    print("prompt_mode:", args.prompt_mode)
    print("--- pred ---")
    print(pred)
    parsed = parse_localization_xml(pred)
    print("--- parsed ---")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
    if gold:
        print("--- gold ---")
        print(gold)
        cmp = compare_localization(gold, pred)
        print("--- compare ---")
        print(json.dumps(cmp, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

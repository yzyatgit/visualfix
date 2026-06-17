#!/usr/bin/env python3
"""视觉消融：同一 HTML，正确双图 vs 无关双图，对比生成是否变化。"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from PIL import Image

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_html_repair import (
    DEFAULT_USER_PROMPT_LINE_FIX,
    FIX_PLAN_FORMAT_DOC,
    discover_parquet_files,
    format_fix_plan,
    iter_parquet_rows,
    parse_fix_plan,
)
from yzy.training.qwen_vl_messages import filter_generate_inputs


def _load_row(glob_pat: str, index: int) -> dict:
    for i, row in enumerate(iter_parquet_rows(discover_parquet_files(glob_pat), task="line_fix")):
        if i == index:
            return row
    raise IndexError(f"index {index} not found in {glob_pat}")


def _bytes_to_image(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")


def _generate(
    model,
    processor,
    *,
    html_bug: str,
    image_bug: Image.Image,
    image_fine: Image.Image,
    max_new_tokens: int,
) -> str:
    import torch

    user_text = DEFAULT_USER_PROMPT_LINE_FIX.format(
        format_doc=FIX_PLAN_FORMAT_DOC,
        html_bug=html_bug,
    )
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_bug},
                {"type": "image", "image": image_fine},
                {"type": "text", "text": user_text},
            ],
        }
    ]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image_bug, image_fine],
        return_tensors="pt",
        padding=True,
    )
    inputs = {
        k: v.to(model.device) if hasattr(v, "to") else v
        for k, v in filter_generate_inputs(inputs).items()
    }
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main() -> int:
    p = argparse.ArgumentParser(description="视觉消融：正确图 vs 无关图")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument(
        "--adapter",
        default="/root/autodl-tmp/yzy/finetuned_models/slot_1/lora_adapter",
        help="Plan B @ step 200",
    )
    p.add_argument("--parquet-glob", default="/root/autodl-tmp/zbr/validation/*.parquet")
    p.add_argument("--sample-index", type=int, default=0, help="HTML/正确图来源样本")
    p.add_argument(
        "--wrong-bug-index",
        type=int,
        default=500,
        help="无关图1：另一条的 image_bug",
    )
    p.add_argument(
        "--wrong-fine-index",
        type=int,
        default=1500,
        help="无关图2：另一条的 image_fine",
    )
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--image-max-pixels", type=int, default=196608)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    row = _load_row(args.parquet_glob, args.sample_index)
    row_wb = _load_row(args.parquet_glob, args.wrong_bug_index)
    row_wf = _load_row(args.parquet_glob, args.wrong_fine_index)

    html = row["html_bug"]
    gold = format_fix_plan(type_=row["type"], line_num=row["line_num"], line_fix=row["line_fix"])

    img_ok_bug = _bytes_to_image(row["image_bug"])
    img_ok_fine = _bytes_to_image(row["image_fine"])
    img_wrong_bug = _bytes_to_image(row_wb["image_bug"])
    img_wrong_fine = _bytes_to_image(row_wf["image_fine"])

    load_kw: dict = dict(
        trust_remote_code=True,
        device_map={"": 0} if args.device == "cuda" else "cpu",
        attn_implementation="sdpa",
    )
    if args.device == "cuda":
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kw["torch_dtype"] = torch.bfloat16

    print(f"[load] adapter={args.adapter}", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.base_model, **load_kw)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    if getattr(processor, "image_processor", None) is not None and args.image_max_pixels:
        processor.image_processor.max_pixels = args.image_max_pixels

    print("[run] 正常：本样本 bug 图 + fine 图", flush=True)
    pred_ok = _generate(
        model, processor, html_bug=html, image_bug=img_ok_bug, image_fine=img_ok_fine, max_new_tokens=args.max_new_tokens
    )
    print("[run] 乱序：无关 bug 图 + 无关 fine 图（不同样本）", flush=True)
    pred_wrong = _generate(
        model,
        processor,
        html_bug=html,
        image_bug=img_wrong_bug,
        image_fine=img_wrong_fine,
        max_new_tokens=args.max_new_tokens,
    )

    ok_p = parse_fix_plan(pred_ok)
    wrong_p = parse_fix_plan(pred_wrong)
    same_text = pred_ok.strip() == pred_wrong.strip()
    same_parsed = ok_p == wrong_p

    lines = [
        "=" * 60,
        "视觉消融（Plan B）",
        f"adapter: {args.adapter}",
        f"HTML 样本 index={args.sample_index}  type={row['type']!r}  line_num={row['line_num']}",
        f"无关图: bug←index {args.wrong_bug_index}  fine←index {args.wrong_fine_index}",
        "",
        "--- gold ---",
        gold,
        "",
        "--- 正常图 pred ---",
        pred_ok.strip(),
        json.dumps(ok_p, ensure_ascii=False, indent=2),
        "",
        "--- 乱序图 pred ---",
        pred_wrong.strip(),
        json.dumps(wrong_p, ensure_ascii=False, indent=2),
        "",
        f"原文完全相同: {same_text}",
        f"解析后 JSON 完全相同: {same_parsed}",
        "",
        "解读: 若两者几乎一样 → 模型主要在做「看 HTML 猜模板」，几乎没用视觉。",
    ]
    report = "\n".join(lines)
    print(report, flush=True)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"[wrote] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""B3 视觉消融：固定 css_snippet，正常双图 vs 无关双图，对比 repair 输出。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b3_repair import compare_repair, iter_b3_parquet_rows, parse_repair_xml
from yzy.data.parquet_html_repair import discover_parquet_files


def _row_at(glob_pat: str, index: int) -> dict:
    files = discover_parquet_files(glob_pat)
    for i, row in enumerate(iter_b3_parquet_rows(files)):
        if i == index:
            return row
    raise IndexError(index)


def _run_infer(
    *,
    adapter: str,
    base_model: str,
    bug_b: bytes,
    fine_b: bytes,
    css_snippet: str,
    candidates,
    prompt_mode: str,
    image_max_pixels: int,
    device: str,
) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    from yzy.data.parquet_b3_repair import row_to_messages_b3_repair
    from yzy.training.b3_property_constrained_generate import generate_b3_repair
    from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

    messages = row_to_messages_b3_repair(
        image_bug_png=bug_b,
        image_fine_png=fine_b,
        gt_repair_xml="",
        prompt_mode=prompt_mode,  # type: ignore[arg-type]
        css_snippet=css_snippet,
    )[:-1]
    messages = resolve_message_images_inplace(list(messages))

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model,
        quantization_config=bnb,
        device_map={"": 0} if device == "cuda" else "cpu",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    if getattr(processor, "image_processor", None) is not None and image_max_pixels:
        processor.image_processor.max_pixels = image_max_pixels

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images = [
        b["image"]
        for turn in messages
        for b in turn.get("content", [])
        if b.get("type") == "image"
    ]
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    inputs = {
        k: v.to(model.device) if hasattr(v, "to") else v
        for k, v in filter_generate_inputs(inputs).items()
    }
    with torch.inference_mode():
        out = generate_b3_repair(
            model,
            inputs=inputs,
            processor=processor,
            max_new_tokens=192,
            candidates=candidates,
            constrain_property=True,
        )
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def main() -> int:
    p = argparse.ArgumentParser(description="B3 视觉消融")
    p.add_argument("--adapter", required=True)
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--glob", default="/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet")
    p.add_argument("--sample-index", type=int, default=0)
    p.add_argument("--wrong-bug-index", type=int, default=500)
    p.add_argument("--wrong-fine-index", type=int, default=1500)
    p.add_argument(
        "--prompt-mode",
        default="vision_only",
        choices=["vision_only", "with_type", "full", "images_only"],
    )
    p.add_argument("--image-max-pixels", type=int, default=262144)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    base_row = _row_at(args.glob, args.sample_index)
    wrong_bug = _row_at(args.glob, args.wrong_bug_index)
    wrong_fine = _row_at(args.glob, args.wrong_fine_index)
    gold = base_row["gt_repair_xml"]
    css = "" if args.prompt_mode == "images_only" else base_row.get("css_snippet", "")
    cands = base_row.get("candidates")

    pred_ok = _run_infer(
        adapter=args.adapter,
        base_model=args.base_model,
        bug_b=base_row["image_bug"],
        fine_b=base_row["image_fine"],
        css_snippet=css,
        candidates=cands,
        prompt_mode=args.prompt_mode,
        image_max_pixels=args.image_max_pixels,
        device=args.device,
    )
    pred_wrong = _run_infer(
        adapter=args.adapter,
        base_model=args.base_model,
        bug_b=wrong_bug["image_bug"],
        fine_b=wrong_fine["image_fine"],
        css_snippet=css,
        candidates=cands,
        prompt_mode=args.prompt_mode,
        image_max_pixels=args.image_max_pixels,
        device=args.device,
    )

    same_text = pred_ok.strip() == pred_wrong.strip()
    cmp_ok = compare_repair(gold, pred_ok)
    cmp_wrong = compare_repair(gold, pred_wrong)
    p_ok = parse_repair_xml(pred_ok)
    p_wrong = parse_repair_xml(pred_wrong)
    same_parsed = p_ok == p_wrong

    lines = [
        "B3 视觉消融",
        f"prompt_mode={args.prompt_mode}",
        f"base index={args.sample_index}  wrong bug={args.wrong_bug_index} fine={args.wrong_fine_index}",
        f"css_snippet:\n{css if css else '(omitted — images only)'}",
        f"gold:\n{gold}",
        f"正常 pred:\n{pred_ok}",
        f"乱序 pred:\n{pred_wrong}",
        f"正常 strict_ok={cmp_ok['strict_ok']} 乱序 strict_ok={cmp_wrong['strict_ok']}",
        f"原文相同: {same_text}",
        f"解析相同: {same_parsed}",
    ]
    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""B2 视觉消融：固定样本，正常双图 vs 无关双图，对比 localization 输出。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b2_localization import parse_localization_xml
from yzy.data.parquet_html_repair import discover_parquet_files
from yzy.data.parquet_b2_localization import iter_b2_parquet_rows


def _row_at(glob_pat: str, index: int) -> dict:
    files = discover_parquet_files(glob_pat)
    for i, row in enumerate(iter_b2_parquet_rows(files)):
        if i == index:
            return row
    raise IndexError(index)


def _run_infer(
    *,
    adapter: str,
    base_model: str,
    outline_b: bytes,
    refer_b: bytes,
    prompt_mode: str,
    depth,
    parent_selector,
    colour_map,
    device: str,
) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    from yzy.data.parquet_b2_localization import row_to_messages_b2_localization
    from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

    messages = row_to_messages_b2_localization(
        image_refer_png=refer_b,
        image_outline_png=outline_b,
        gt_xml="",
        prompt_mode=prompt_mode,  # type: ignore[arg-type]
        depth=depth,
        parent_selector=parent_selector,
        colour_map=colour_map,
    )[:-1]
    messages = resolve_message_images_inplace(messages)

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
    )
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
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
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--glob", default="/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet")
    p.add_argument("--sample-index", type=int, default=0)
    p.add_argument("--wrong-index", type=int, default=500)
    p.add_argument(
        "--prompt-mode",
        default="vision_only_no_type",
        choices=["vision_only", "vision_only_no_type", "full"],
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    base_row = _row_at(args.glob, args.sample_index)
    wrong_row = _row_at(args.glob, args.wrong_index)
    gold = base_row["gt_xml"]

    pred_ok = _run_infer(
        adapter=args.adapter,
        base_model=args.base_model,
        outline_b=base_row["image_outline"],
        refer_b=base_row["image_refer"],
        prompt_mode=args.prompt_mode,
        depth=base_row.get("depth"),
        parent_selector=base_row.get("parent_selector"),
        colour_map=base_row.get("colour_map"),
        device=args.device,
    )
    pred_wrong = _run_infer(
        adapter=args.adapter,
        base_model=args.base_model,
        outline_b=wrong_row["image_outline"],
        refer_b=wrong_row["image_refer"],
        prompt_mode=args.prompt_mode,
        depth=base_row.get("depth"),
        parent_selector=base_row.get("parent_selector"),
        colour_map=base_row.get("colour_map"),
        device=args.device,
    )

    same_text = pred_ok.strip() == pred_wrong.strip()
    p_ok = parse_localization_xml(pred_ok)
    p_wrong = parse_localization_xml(pred_wrong)
    same_parsed = p_ok == p_wrong

    lines = [
        "B2 视觉消融",
        f"prompt_mode={args.prompt_mode}",
        f"base index={args.sample_index}  wrong images from index={args.wrong_index}",
        f"gold:\n{gold}",
        f"正常 pred:\n{pred_ok}",
        f"乱序 pred:\n{pred_wrong}",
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

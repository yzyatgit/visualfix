#!/usr/bin/env python3
"""从验证集抽 N 条，CPU 推理对比 gold（不占用训练 GPU）。"""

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
from yzy.training.line_fix_metrics import compare_parsed_plans
from yzy.training.qwen_vl_messages import filter_generate_inputs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--adapter", required=True)
    p.add_argument("--parquet-glob", default="/root/autodl-tmp/zbr/validation/*.parquet")
    p.add_argument("-n", type=int, default=8)
    p.add_argument("--offset", type=int, default=0, help="跳过前几条（与 strict eval 顺序一致时可设 0）")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--image-max-pixels", type=int, default=196608)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--out", default=None, help="结果写入文件")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    rows: list[dict] = []
    for i, row in enumerate(iter_parquet_rows(discover_parquet_files(args.parquet_glob), task="line_fix")):
        if i < args.offset:
            continue
        rows.append(row)
        if len(rows) >= args.n:
            break
    if not rows:
        raise SystemExit("未读到验证样本")

    load_kw: dict = dict(
        trust_remote_code=True,
        device_map=args.device,
        attn_implementation="sdpa",
    )
    if args.device == "cpu":
        load_kw["torch_dtype"] = torch.bfloat16
    else:
        from transformers import BitsAndBytesConfig

        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    print(f"[load] base={args.base_model} adapter={args.adapter} device={args.device}", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.base_model, **load_kw)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    if getattr(processor, "image_processor", None) is not None and args.image_max_pixels:
        processor.image_processor.max_pixels = args.image_max_pixels

    lines: list[str] = []
    per_sample: list[dict] = []
    for idx, row in enumerate(rows):
        gold = format_fix_plan(
            type_=row["type"],
            line_num=row["line_num"],
            line_fix=row["line_fix"],
        )
        bug_img = Image.open(io.BytesIO(row["image_bug"])).convert("RGB")
        fine_img = Image.open(io.BytesIO(row["image_fine"])).convert("RGB")
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": bug_img},
                    {"type": "image", "image": fine_img},
                    {
                        "type": "text",
                        "text": DEFAULT_USER_PROMPT_LINE_FIX.format(
                            format_doc=FIX_PLAN_FORMAT_DOC,
                            html_bug=row["html_bug"],
                        ),
                    },
                ],
            }
        ]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images = [b["image"] for turn in msgs for b in turn.get("content", []) if b.get("type") == "image"]
        inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
        inputs = {
            k: v.to(model.device) if hasattr(v, "to") else v
            for k, v in filter_generate_inputs(inputs).items()
        }
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
        pred = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        cmp = compare_parsed_plans(parse_fix_plan(gold), parse_fix_plan(pred))
        per_sample.append(cmp)
        block = [
            f"\n{'='*60}",
            f"样本 {idx}  source={row.get('_source', '?')}",
            f"strict_ok={cmp['strict_ok']}  type_ok={cmp['type_ok']}  "
            f"line_num_ok={cmp['line_num_ok']}  line_fix_ok={cmp['line_fix_ok']}  parse_ok={cmp['parse_ok']}",
            f"--- gold type/nums ---",
            f"type: {row['type']!r}  line_num={row['line_num']}",
            f"--- pred parsed ---",
            json.dumps(parse_fix_plan(pred), ensure_ascii=False, indent=2),
            f"--- pred raw (前 800 字) ---",
            pred[:800] + ("..." if len(pred) > 800 else ""),
            f"--- gold raw (前 400 字) ---",
            gold[:400] + ("..." if len(gold) > 400 else ""),
        ]
        text_block = "\n".join(block)
        print(text_block, flush=True)
        lines.append(text_block)

    if args.out:
        Path(args.out).write_text("\n".join(lines), encoding="utf-8")
        print(f"\n[wrote] {args.out}", flush=True)

    n = len(per_sample)
    if n:
        agg = {k: sum(1 for s in per_sample if s.get(k)) / n for k in ("parse_ok", "type_ok", "line_num_ok", "line_fix_ok", "strict_ok")}
        print(
            f"\n[aggregate n={n}] strict={agg['strict_ok']:.3f} parse={agg['parse_ok']:.3f} "
            f"type={agg['type_ok']:.3f} line_num={agg['line_num_ok']:.3f} line_fix={agg['line_fix_ok']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

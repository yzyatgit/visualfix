#!/usr/bin/env python3
"""B3 纯文本基线：Qwen2.5-7B-Instruct 零样本，仅 css_snippet，无图。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b3_repair import (
    REPAIR_FORMAT_DOC,
    compare_repair,
    iter_b3_parquet_rows,
    parse_repair_xml,
)
from yzy.data.parquet_html_repair import discover_parquet_files

TEXT_ONLY_USER = """[REPAIR]
以下为当前目标元素的 CSS 规则片段（可能不完整）：
{css_snippet}

请仅根据片段中的取值，推断应修改哪一个 CSS 属性，并输出旧值与新值（你无法看到截图）。

{format_doc}"""


def main() -> int:
    p = argparse.ArgumentParser(description="B3 纯文本 Qwen2.5-7B 零样本 strict 评测")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model_text")
    p.add_argument("--glob", default="/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet")
    p.add_argument("--max-samples", type=int, default=50)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-new-tokens", type=int, default=192)
    args = p.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.eval()
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    files = discover_parquet_files(args.glob)
    records = []
    strict_ok = 0

    for i, row in enumerate(iter_b3_parquet_rows(files)):
        if len(records) >= args.max_samples:
            break
        user = TEXT_ONLY_USER.format(
            css_snippet=row.get("css_snippet", ""),
            format_doc=REPAIR_FORMAT_DOC,
        )
        messages = [{"role": "user", "content": user}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        pred = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        gold = row["gt_repair_xml"]
        cmp = compare_repair(gold, pred)
        strict_ok += int(cmp["strict_ok"])
        records.append(
            {
                "idx": i,
                "strict_ok": cmp["strict_ok"],
                "gold": gold,
                "pred": pred,
                "css_snippet_len": len(str(row.get("css_snippet") or "")),
            }
        )
        print(f"[{len(records)}/{args.max_samples}] idx={i} strict={cmp['strict_ok']}")

    acc = strict_ok / len(records) if records else 0.0
    summary = {
        "base_model": args.base_model,
        "zeroshot": True,
        "n": len(records),
        "strict_acc": acc,
        "overall": {"n": len(records), "strict_acc": acc},
        "note": "zero-shot text-only, no LoRA, no images",
    }
    (out_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

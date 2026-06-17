#!/usr/bin/env python3
"""B3 最小化修复错例分析：生成预测 + 按 defect_type / 候选数等分层统计。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from yzy.data.parquet_b3_repair import (
    candidates_list,
    compare_repair,
    iter_b3_parquet_rows,
    parse_repair_xml,
    row_to_messages_b3_repair,
)
from yzy.data.parquet_html_repair import discover_parquet_files
from yzy.training.b3_property_constrained_generate import generate_b3_repair
from yzy.training.line_fix_metrics import assistant_text_from_messages
from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

from vlm_api_client import SYSTEM_B3, VlmApiClient

DEFAULT_PROMPT_MODE = "vision_only"
B3_PROMPT_MODES = ["vision_only", "with_type", "full", "images_only", "with_candidates"]


def _row_prompt_kwargs(row: dict[str, Any], prompt_mode: str) -> dict[str, Any]:
    mode = str(prompt_mode).strip().lower()
    kwargs: dict[str, Any] = {"css_snippet": row.get("css_snippet", "")}
    if mode in {"with_type", "full"}:
        kwargs["defect_type"] = row.get("defect_type")
    if mode == "full":
        kwargs["selector"] = row.get("selector")
        kwargs["propagation"] = row.get("propagation")
    if mode == "with_candidates":
        kwargs["candidates"] = row.get("candidates")
    return kwargs


def _load_model(base_model: str, adapter: str | None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = str(Path(base_model).resolve())
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base,
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, str(Path(adapter).resolve()))
    model.eval()
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    return model, processor


def _predict_one(
    model,
    processor,
    row: dict[str, Any],
    *,
    prompt_mode: str,
    image_max_pixels: int,
    max_new_tokens: int,
    constrain_property: bool,
) -> tuple[str, str]:
    messages = row_to_messages_b3_repair(
        image_bug_png=row["image_bug"],
        image_fine_png=row["image_fine"],
        gt_repair_xml=row["gt_repair_xml"],
        prompt_mode=prompt_mode,  # type: ignore[arg-type]
        **_row_prompt_kwargs(row, prompt_mode),
    )
    gold = assistant_text_from_messages(messages)
    prompt_msgs = messages[:-1]
    prompt_msgs = resolve_message_images_inplace(list(prompt_msgs))

    if getattr(processor, "image_processor", None) is not None and image_max_pixels:
        processor.image_processor.max_pixels = image_max_pixels

    text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    images: list[Any] = []
    for turn in prompt_msgs:
        for block in turn.get("content", []):
            if block.get("type") == "image":
                images.append(block["image"])

    inputs = processor(text=[text], images=images or None, return_tensors="pt", padding=True)
    inputs = {
        k: v.to(model.device) if hasattr(v, "to") else v
        for k, v in filter_generate_inputs(inputs).items()
    }
    with torch.inference_mode():
        out = generate_b3_repair(
            model,
            inputs=inputs,
            processor=processor,
            max_new_tokens=max_new_tokens,
            candidates=row.get("candidates"),
            constrain_property=constrain_property,
        )
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    pred = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return pred, gold


def _predict_one_api(
    client: VlmApiClient,
    row: dict[str, Any],
    *,
    prompt_mode: str,
) -> tuple[str, str]:
    messages = row_to_messages_b3_repair(
        image_bug_png=row["image_bug"],
        image_fine_png=row["image_fine"],
        gt_repair_xml=row["gt_repair_xml"],
        prompt_mode=prompt_mode,  # type: ignore[arg-type]
        **_row_prompt_kwargs(row, prompt_mode),
    )
    gold = assistant_text_from_messages(messages)
    prompt_msgs = resolve_message_images_inplace(list(messages[:-1]))
    pred = client.complete(prompt_msgs)
    return pred, gold


def _error_kind(cmp: dict[str, bool]) -> str:
    if cmp.get("strict_ok"):
        return "ok"
    if not cmp.get("parse_ok"):
        return "parse_fail"
    prop = cmp.get("property_ok", False)
    old = cmp.get("old_value_ok", False)
    new = cmp.get("new_value_ok", False)
    if not prop:
        return "property_wrong"
    if old and not new:
        return "new_only"
    if new and not old:
        return "old_only"
    return "old_and_new"


def _rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def _summarize_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    strict = sum(1 for r in records if r["strict_ok"])
    prop = sum(1 for r in records if r["property_ok"])
    old = sum(1 for r in records if r["old_value_ok"])
    new = sum(1 for r in records if r["new_value_ok"])
    kinds = Counter(r["error_kind"] for r in records)
    return {
        "n": n,
        "strict_acc": _rate(strict, n),
        "property_acc": _rate(prop, n),
        "old_value_acc": _rate(old, n),
        "new_value_acc": _rate(new, n),
        "error_kinds": dict(kinds),
    }


def _value_confusion(records: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    rows = []
    key_ok = f"{field}_ok"
    for r in records:
        if r.get(key_ok) or not r.get("parse_ok"):
            continue
        g = r.get(f"gold_{field}")
        p = r.get(f"pred_{field}")
        if g is None or p is None:
            continue
        rows.append({"gold": g, "pred": p, "idx": r["sample_idx"], "property": r.get("gold_property")})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="B3 repair 错例分析")
    p.add_argument("--provider", choices=["local", "api"], default="local")
    p.add_argument("--adapter", default=None, help="LoRA adapter；与 --no-adapter 互斥")
    p.add_argument("--no-adapter", action="store_true", help="零样本：仅基座 VLM，不加载 LoRA")
    p.add_argument("--api-model", default="qwen-vl-max", help="DashScope 视觉语言模型")
    p.add_argument("--api-env-file", default=None, help="可选 .env（仅读取 Key/URL，不跑 yx）")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument(
        "--glob",
        default="/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--append",
        action="store_true",
        help="追加到已有 records.jsonl（用于冒烟后 offset 续跑）",
    )
    p.add_argument("--image-max-pixels", type=int, default=262144)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--constrain-property", action="store_true", default=True)
    p.add_argument("--no-constrain-property", action="store_false", dest="constrain_property")
    p.add_argument("--prompt-mode", default=DEFAULT_PROMPT_MODE, choices=B3_PROMPT_MODES)
    args = p.parse_args()
    if args.provider == "api":
        if args.adapter or args.no_adapter:
            raise SystemExit("--provider api 时不要指定 --adapter / --no-adapter")
    else:
        if args.no_adapter and args.adapter:
            raise SystemExit("不能同时指定 --adapter 与 --no-adapter")
        if not args.no_adapter and not args.adapter:
            raise SystemExit("需要 --adapter 或 --no-adapter")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = processor = None
    api_client: VlmApiClient | None = None
    if args.provider == "api":
        api_client = VlmApiClient.from_env(
            model=args.api_model,
            system=SYSTEM_B3,
            env_file=args.api_env_file,
        )
        print(f"[api] model={api_client.model} base={api_client.base_url}")
    else:
        model, processor = _load_model(args.base_model, None if args.no_adapter else args.adapter)
        if getattr(processor, "image_processor", None) is not None:
            processor.image_processor.max_pixels = args.image_max_pixels

    files = discover_parquet_files(args.glob)
    records: list[dict[str, Any]] = []
    records_path = out_dir / "records.jsonl"
    if args.append and records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        print(f"[append] loaded {len(records)} existing records")

    new_count = 0
    for i, row in enumerate(iter_b3_parquet_rows(files)):
        if i < args.offset:
            continue
        if new_count >= args.max_samples:
            break

        if api_client is not None:
            pred_text, gold_text = _predict_one_api(
                api_client,
                row,
                prompt_mode=args.prompt_mode,
            )
        else:
            pred_text, gold_text = _predict_one(
                model,
                processor,
                row,
                prompt_mode=args.prompt_mode,
                image_max_pixels=args.image_max_pixels,
                max_new_tokens=args.max_new_tokens,
                constrain_property=args.constrain_property,
            )
        cmp = compare_repair(gold_text, pred_text)
        g = parse_repair_xml(gold_text)
        pr = parse_repair_xml(pred_text)
        cands = candidates_list(row.get("candidates"))

        rec = {
            "sample_idx": i,
            "strict_ok": cmp["strict_ok"],
            "parse_ok": cmp["parse_ok"],
            "property_ok": cmp["property_ok"],
            "old_value_ok": cmp["old_value_ok"],
            "new_value_ok": cmp["new_value_ok"],
            "error_kind": _error_kind(cmp),
            "gold_property": g.get("property"),
            "pred_property": pr.get("property"),
            "gold_old_value": g.get("old_value"),
            "pred_old_value": pr.get("old_value"),
            "gold_new_value": g.get("new_value"),
            "pred_new_value": pr.get("new_value"),
            "pred_in_candidates": pr.get("property") in {c.lower() for c in cands} if pr.get("property") else False,
            "defect_type": row.get("defect_type"),
            "propagation": row.get("propagation"),
            "n_candidates": len(cands),
            "strategy_idx": row.get("strategy_idx"),
            "snippet_empty": row.get("snippet_empty"),
            "css_snippet_len": len(str(row.get("css_snippet") or "")),
            "source": row.get("_source"),
            "gold_xml": gold_text,
            "pred_xml": pred_text,
        }
        records.append(rec)
        new_count += 1
        print(
            f"[{len(records)} total, +{new_count}/{args.max_samples}] idx={i} strict={cmp['strict_ok']} "
            f"kind={rec['error_kind']} type={rec['defect_type']} n_cand={rec['n_candidates']}"
        )

    by_defect_type: dict[str, list] = defaultdict(list)
    by_n_candidates: dict[str, list] = defaultdict(list)
    by_propagation: dict[str, list] = defaultdict(list)
    by_error_kind: dict[str, list] = defaultdict(list)
    for r in records:
        by_defect_type[str(r.get("defect_type"))].append(r)
        by_n_candidates[str(r.get("n_candidates"))].append(r)
        by_propagation[str(r.get("propagation"))].append(r)
        by_error_kind[str(r.get("error_kind"))].append(r)

    summary = {
        "provider": args.provider,
        "api_model": api_client.model if api_client else None,
        "adapter": None if args.provider == "api" or args.no_adapter else str(args.adapter),
        "zeroshot": args.no_adapter if args.provider == "local" else False,
        "prompt_mode": args.prompt_mode,
        "glob": args.glob,
        "max_samples": args.max_samples,
        "offset": args.offset,
        "image_max_pixels": args.image_max_pixels,
        "constrain_property": args.constrain_property,
        "overall": _summarize_bucket(records),
        "by_defect_type": {k: _summarize_bucket(v) for k, v in sorted(by_defect_type.items())},
        "by_n_candidates": {k: _summarize_bucket(v) for k, v in sorted(by_n_candidates.items(), key=lambda x: int(x[0]) if str(x[0]).isdigit() else 0)},
        "by_propagation": {k: _summarize_bucket(v) for k, v in sorted(by_propagation.items())},
        "by_error_kind": {k: len(v) for k, v in sorted(by_error_kind.items())},
        "property_confusion_top": _top_confusions(records, "property"),
        "new_value_confusion_top": _top_confusions(records, "new_value", max_items=30),
    }

    (out_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== overall ===")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    print("\n=== by_defect_type ===")
    print(json.dumps(summary["by_defect_type"], ensure_ascii=False, indent=2))
    print(f"\nwritten: {out_dir / 'summary.json'}")
    return 0


def _top_confusions(records: list[dict[str, Any]], field: str, max_items: int = 20) -> list[dict[str, Any]]:
    key_ok = f"{field}_ok" if field != "property" else "property_ok"
    gold_key = f"gold_{field}" if field != "property" else "gold_property"
    pred_key = f"pred_{field}" if field != "property" else "pred_property"
    ctr: Counter[tuple[str, str]] = Counter()
    for r in records:
        if r.get(key_ok) or not r.get("parse_ok"):
            continue
        g, p = r.get(gold_key), r.get(pred_key)
        if g is None or p is None:
            continue
        ctr[(str(g), str(p))] += 1
    return [
        {"gold": g, "pred": p, "count": c}
        for (g, p), c in ctr.most_common(max_items)
    ]


if __name__ == "__main__":
    raise SystemExit(main())

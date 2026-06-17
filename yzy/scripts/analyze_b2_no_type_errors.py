#!/usr/bin/env python3
"""lora_b2_no_type 错例分析：生成预测 + 按 depth/候选数/propagation 分层统计。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = Path(__file__).resolve().parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import torch
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from b2_image_stages import export_sample_images, row_meta
from yzy.data.parquet_b2_localization import (
    compare_localization,
    iter_b2_parquet_rows,
    parse_localization_xml,
    row_to_messages_b2_localization,
    strip_defect_type_from_xml,
)
from yzy.data.parquet_html_repair import discover_parquet_files
from yzy.training.b2_colour_constrained_generate import (
    colour_vocab_from_map,
    generate_b2_localization,
)
from yzy.training.line_fix_metrics import assistant_text_from_messages
from yzy.training.qwen_vl_messages import filter_generate_inputs, resolve_message_images_inplace

from vlm_api_client import SYSTEM_B2, VlmApiClient

DEFAULT_PROMPT_MODE = "vision_only_no_type"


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
    constrain_colour: bool,
) -> str:
    messages = row_to_messages_b2_localization(
        image_refer_png=row["image_refer"],
        image_outline_png=row["image_outline"],
        gt_xml=row["gt_xml"],
        prompt_mode=prompt_mode,  # type: ignore[arg-type]
        depth=row.get("depth"),
        parent_selector=row.get("parent_selector"),
        colour_map=row.get("colour_map"),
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
        out = generate_b2_localization(
            model,
            inputs=inputs,
            processor=processor,
            max_new_tokens=max_new_tokens,
            colour_map=row.get("colour_map"),
            constrain_target_colour=constrain_colour,
        )
    trimmed = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0], gold


def _predict_one_api(
    client: VlmApiClient,
    row: dict[str, Any],
    *,
    prompt_mode: str,
) -> tuple[str, str]:
    messages = row_to_messages_b2_localization(
        image_refer_png=row["image_refer"],
        image_outline_png=row["image_outline"],
        gt_xml=row["gt_xml"],
        prompt_mode=prompt_mode,  # type: ignore[arg-type]
        depth=row.get("depth"),
        parent_selector=row.get("parent_selector"),
        colour_map=row.get("colour_map"),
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
    tc = cmp.get("target_colour_ok", False)
    dr = cmp.get("drill_ok", False)
    if not tc and not dr:
        return "both_wrong"
    if not tc:
        return "colour_only"
    return "drill_only"


def _rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def _summarize_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    strict = sum(1 for r in records if r["strict_ok"])
    colour = sum(1 for r in records if r["target_colour_ok"])
    drill = sum(1 for r in records if r["drill_ok"])
    kinds = Counter(r["error_kind"] for r in records)
    return {
        "n": n,
        "strict_acc": _rate(strict, n),
        "colour_acc": _rate(colour, n),
        "drill_acc": _rate(drill, n),
        "error_kinds": dict(kinds),
    }


def _colour_confusion(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in records:
        if r["strict_ok"]:
            continue
        g = r.get("gold_colour")
        p = r.get("pred_colour")
        if g is None or p is None:
            continue
        rows.append({"gold": g, "pred": p, "idx": r["sample_idx"]})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="B2 no_type 错例分析")
    p.add_argument("--provider", choices=["local", "api"], default="local")
    p.add_argument("--adapter", default=None, help="LoRA adapter；与 --no-adapter 互斥")
    p.add_argument("--no-adapter", action="store_true", help="零样本：仅基座 VLM，不加载 LoRA")
    p.add_argument("--api-model", default="qwen-vl-max", help="DashScope 视觉语言模型")
    p.add_argument("--api-env-file", default=None, help="可选 .env（仅读取 Key/URL，不跑 yx）")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument(
        "--glob",
        default="/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--append",
        action="store_true",
        help="追加到已有 records.jsonl（用于冒烟后 offset 续跑）",
    )
    p.add_argument("--image-max-pixels", type=int, default=262144)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--constrain-colour", action="store_true", default=True)
    p.add_argument("--no-constrain-colour", action="store_false", dest="constrain_colour")
    p.add_argument("--export-error-images", action="store_true", default=True)
    p.add_argument("--no-export-error-images", action="store_false", dest="export_error_images")
    p.add_argument(
        "--prompt-mode",
        default=DEFAULT_PROMPT_MODE,
        choices=["vision_only_no_type", "full"],
        help="vision_only_no_type=训练对齐；full=注入 depth/parent-selector/colour-map",
    )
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
    err_img_dir = out_dir / "error_images"

    model = processor = None
    api_client: VlmApiClient | None = None
    if args.provider == "api":
        api_client = VlmApiClient.from_env(
            model=args.api_model,
            system=SYSTEM_B2,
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
    for i, row in enumerate(iter_b2_parquet_rows(files)):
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
                constrain_colour=args.constrain_colour,
            )
        gold_use = strip_defect_type_from_xml(gold_text)
        cmp = compare_localization(gold_use, pred_text, include_defect_type=False)
        g = parse_localization_xml(gold_use)
        pr = parse_localization_xml(pred_text)
        meta = row_meta(row)
        allowed = colour_vocab_from_map(row.get("colour_map"))

        rec = {
            "sample_idx": i,
            "strict_ok": cmp["strict_ok"],
            "parse_ok": cmp["parse_ok"],
            "target_colour_ok": cmp["target_colour_ok"],
            "drill_ok": cmp["drill_ok"],
            "error_kind": _error_kind(cmp),
            "gold_colour": g.get("target_colour"),
            "pred_colour": pr.get("target_colour"),
            "gold_drill": g.get("drill"),
            "pred_drill": pr.get("drill"),
            "pred_in_colour_vocab": pr.get("target_colour") in allowed if pr.get("target_colour") else False,
            "depth": meta.get("depth"),
            "propagation": meta.get("propagation"),
            "n_colours": meta.get("n_colours"),
            "source": meta.get("source"),
            "gold_xml": gold_use,
            "pred_xml": pred_text,
        }
        records.append(rec)
        new_count += 1
        print(
            f"[{len(records)} total, +{new_count}/{args.max_samples}] idx={i} strict={cmp['strict_ok']} "
            f"kind={rec['error_kind']} depth={meta.get('depth')} n_colours={meta.get('n_colours')}"
        )

        if args.export_error_images and processor is not None and not cmp["strict_ok"]:
            export_sample_images(
                sample_idx=i,
                outline_png=row["image_outline"],
                refer_png=row["image_refer"],
                out_dir=err_img_dir / f"sample_{i:05d}",
                processor=processor,
                meta={**meta, **{k: rec[k] for k in ("gold_colour", "pred_colour", "gold_drill", "pred_drill", "error_kind")}},
            )

    by_depth: dict[str, list] = defaultdict(list)
    by_n_colours: dict[str, list] = defaultdict(list)
    by_propagation: dict[str, list] = defaultdict(list)
    for r in records:
        by_depth[str(r.get("depth"))].append(r)
        by_n_colours[str(r.get("n_colours"))].append(r)
        by_propagation[str(r.get("propagation"))].append(r)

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
        "constrain_colour": args.constrain_colour,
        "overall": _summarize_bucket(records),
        "by_depth": {k: _summarize_bucket(v) for k, v in sorted(by_depth.items(), key=lambda x: (x[0] == "None", x[0]))},
        "by_n_colours": {k: _summarize_bucket(v) for k, v in sorted(by_n_colours.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 0)},
        "by_propagation": {k: _summarize_bucket(v) for k, v in sorted(by_propagation.items())},
        "colour_confusion": _colour_confusion(records),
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
    print("\n=== by_depth ===")
    print(json.dumps(summary["by_depth"], ensure_ascii=False, indent=2))
    print(f"\nwritten: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

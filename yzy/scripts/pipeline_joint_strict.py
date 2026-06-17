#!/usr/bin/env python3
"""FR-L1：同 B3 样本上串联 B2+B3 strict，对比独立乘积 p_B2*p_B3。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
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

from analyze_b2_no_type_errors import _predict_one as b2_predict
from analyze_b3_errors import _predict_one as b3_predict
from yzy.data.parquet_b2_localization import (
    compare_localization,
    iter_b2_parquet_rows,
    strip_defect_type_from_xml,
)
from yzy.data.parquet_b3_repair import compare_repair, iter_b3_parquet_rows
from yzy.data.parquet_html_repair import discover_parquet_files


def _load_vlm(base_model: str, adapter: str):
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
    model = PeftModel.from_pretrained(model, str(Path(adapter).resolve()))
    model.eval()
    processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    return model, processor


def _pair_key_b2(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("target_selector") or ""), str(row.get("propagation") or ""))


def _pair_key_b3(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("selector") or ""), str(row.get("propagation") or ""))


def _build_b3_lookup(b3_glob: str) -> dict[tuple[str, str], list[tuple[int, dict[str, Any]]]]:
    lookup: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    files = discover_parquet_files(b3_glob)
    for idx, row in enumerate(iter_b3_parquet_rows(files)):
        lookup[_pair_key_b3(row)].append((idx, row))
    return lookup


def _iter_paired_rows_index(b2_glob: str, b3_glob: str):
    b2_files = discover_parquet_files(b2_glob)
    b3_files = discover_parquet_files(b3_glob)
    b2_it = iter_b2_parquet_rows(b2_files)
    b3_it = iter_b3_parquet_rows(b3_files)
    idx = 0
    while True:
        try:
            b2_row = next(b2_it)
            b3_row = next(b3_it)
        except StopIteration:
            break
        yield idx, b2_row, b3_row, _pair_key_b2(b2_row)
        idx += 1


def _iter_paired_rows_case_id(b2_glob: str, b3_glob: str):
    lookup = _build_b3_lookup(b3_glob)
    used_b3: set[int] = set()
    b2_files = discover_parquet_files(b2_glob)
    for b2_idx, b2_row in enumerate(iter_b2_parquet_rows(b2_files)):
        key = _pair_key_b2(b2_row)
        b3_row = None
        b3_idx = None
        for cand_idx, cand_row in lookup.get(key, []):
            if cand_idx in used_b3:
                continue
            b3_idx = cand_idx
            b3_row = cand_row
            used_b3.add(cand_idx)
            break
        yield b2_idx, b2_row, b3_row, key


def main() -> int:
    p = argparse.ArgumentParser(description="FR-L1 joint strict")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--b2-adapter", required=True)
    p.add_argument("--b3-adapter", required=True)
    p.add_argument("--glob-b2", default="/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet")
    p.add_argument("--glob-b3", default="/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet")
    p.add_argument(
        "--pair-mode",
        default="index",
        choices=["index", "case_id"],
        help="index=全局行号 zip；case_id=target_selector|propagation 硬配对",
    )
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--p-b2", type=float, default=0.45)
    p.add_argument("--p-b3", type=float, default=0.57)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    b2_model, b2_proc = _load_vlm(args.base_model, args.b2_adapter)
    b3_model, b3_proc = _load_vlm(args.base_model, args.b3_adapter)

    if args.pair_mode == "index":
        pair_iter = _iter_paired_rows_index(args.glob_b2, args.glob_b3)
    else:
        pair_iter = _iter_paired_rows_case_id(args.glob_b2, args.glob_b3)

    records: list[dict[str, Any]] = []
    b2_ok = b3_ok = joint_ok = 0
    skipped_unmatched = 0

    for i, b2_row, b3_row, pair_key in pair_iter:
        if args.pair_mode == "case_id" and b3_row is None:
            skipped_unmatched += 1
            continue
        if i < args.offset:
            continue
        if len(records) >= args.max_samples:
            break

        b2_pred, b2_gold = b2_predict(
            b2_model,
            b2_proc,
            b2_row,
            prompt_mode="vision_only_no_type",
            image_max_pixels=262144,
            max_new_tokens=256,
            constrain_colour=True,
        )
        b2_gold_use = strip_defect_type_from_xml(b2_gold)
        b2_cmp = compare_localization(b2_gold_use, b2_pred, include_defect_type=False)

        b3_pred, b3_gold = b3_predict(
            b3_model,
            b3_proc,
            b3_row,
            prompt_mode="vision_only",
            image_max_pixels=262144,
            max_new_tokens=192,
            constrain_property=True,
        )
        b3_cmp = compare_repair(b3_gold, b3_pred)

        s2 = bool(b2_cmp["strict_ok"])
        s3 = bool(b3_cmp["strict_ok"])
        sj = s2 and s3
        b2_ok += int(s2)
        b3_ok += int(s3)
        joint_ok += int(sj)
        records.append(
            {
                "sample_idx": i,
                "pair_key": "|".join(pair_key),
                "b2_selector": b2_row.get("target_selector"),
                "b3_selector": b3_row.get("selector") if b3_row else None,
                "b2_strict": s2,
                "b3_strict": s3,
                "joint_strict": sj,
            }
        )

    n = len(records)
    empirical_b2 = b2_ok / n if n else 0.0
    empirical_b3 = b3_ok / n if n else 0.0
    empirical_joint = joint_ok / n if n else 0.0
    independent = args.p_b2 * args.p_b3

    payload = {
        "pair_mode": args.pair_mode,
        "glob_b2": args.glob_b2,
        "glob_b3": args.glob_b3,
        "n": n,
        "skipped_unmatched": skipped_unmatched,
        "empirical": {
            "b2_strict_acc": round(empirical_b2, 4),
            "b3_strict_acc": round(empirical_b3, 4),
            "joint_strict_acc": round(empirical_joint, 4),
        },
        "independent_product": {
            "p_b2": args.p_b2,
            "p_b3": args.p_b3,
            "p_joint": round(independent, 4),
        },
        "delta_joint_vs_product": round(empirical_joint - independent, 4),
        "records": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "records"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""检查 dataset-b3 Parquet schema 与样本预览。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b3_repair import (
    candidates_list,
    compare_repair,
    format_user_prompt_b3,
    iter_b3_parquet_rows,
    parse_repair_xml,
    row_to_messages_b3_repair,
)
from yzy.data.parquet_html_repair import discover_parquet_files


def main() -> int:
    p = argparse.ArgumentParser(description="inspect B3 repair parquet")
    p.add_argument(
        "--glob",
        default="/root/autodl-tmp/zbr/dataset-b3/train/**/*.parquet",
    )
    p.add_argument("--index", type=int, default=0)
    p.add_argument(
        "--prompt-mode",
        default="vision_only",
        choices=["vision_only", "with_type", "full", "images_only", "with_candidates"],
    )
    args = p.parse_args()

    files = discover_parquet_files(args.glob)
    for i, row in enumerate(iter_b3_parquet_rows(files)):
        if i != args.index:
            continue
        print("file:", row.get("_source"))
        print("defect_type:", row.get("defect_type"))
        print("selector:", row.get("selector"))
        print("candidates:", candidates_list(row.get("candidates")))
        print("css_snippet:\n", row.get("css_snippet") or "(empty)")
        print("gt_repair_xml:\n", row.get("gt_repair_xml"))
        print("parsed:", json.dumps(parse_repair_xml(row["gt_repair_xml"]), ensure_ascii=False, indent=2))
        prompt = format_user_prompt_b3(
            prompt_mode=args.prompt_mode,  # type: ignore[arg-type]
            css_snippet=row.get("css_snippet", ""),
            defect_type=row.get("defect_type") if args.prompt_mode != "vision_only" else None,
            selector=row.get("selector") if args.prompt_mode == "full" else None,
            propagation=row.get("propagation") if args.prompt_mode == "full" else None,
        )
        print("\n--- user prompt ---\n", prompt)
        msgs = row_to_messages_b3_repair(
            image_bug_png=row["image_bug"],
            image_fine_png=row["image_fine"],
            gt_repair_xml=row["gt_repair_xml"],
            prompt_mode=args.prompt_mode,  # type: ignore[arg-type]
            css_snippet=row.get("css_snippet", ""),
        )
        cmp = compare_repair(msgs[-1]["content"], msgs[-1]["content"])
        print("\nself-compare strict:", cmp["strict_ok"])
        return 0
    raise IndexError(f"index {args.index} not found")


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""统计 B2/B3 validation 上 selector|propagation 硬配对覆盖率。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b2_localization import iter_b2_parquet_rows
from yzy.data.parquet_b3_repair import iter_b3_parquet_rows
from yzy.data.parquet_html_repair import discover_parquet_files


def _key_b2(row: dict) -> tuple[str, str]:
    return (str(row.get("target_selector") or ""), str(row.get("propagation") or ""))


def _key_b3(row: dict) -> tuple[str, str]:
    return (str(row.get("selector") or ""), str(row.get("propagation") or ""))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--glob-b2", default="/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet")
    p.add_argument("--glob-b3", default="/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet")
    p.add_argument("--max-b2", type=int, default=0, help="0=全量 B2 行")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    b3_lookup: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(iter_b3_parquet_rows(discover_parquet_files(args.glob_b3))):
        b3_lookup[_key_b3(row)].append(idx)

    matched = multi = unmatched = 0
    examples_multi: list[dict] = []
    for b2_idx, row in enumerate(iter_b2_parquet_rows(discover_parquet_files(args.glob_b2))):
        if args.max_b2 and b2_idx >= args.max_b2:
            break
        key = _key_b2(row)
        hits = b3_lookup.get(key, [])
        if len(hits) == 1:
            matched += 1
        elif len(hits) > 1:
            multi += 1
            if len(examples_multi) < 5:
                examples_multi.append({"b2_idx": b2_idx, "pair_key": "|".join(key), "b3_hits": len(hits)})
        else:
            unmatched += 1

    total = matched + multi + unmatched
    payload = {
        "pair_key": "target_selector|propagation <-> selector|propagation",
        "b2_rows_scanned": total,
        "matched_unique": matched,
        "matched_multi": multi,
        "unmatched": unmatched,
        "match_rate": round((matched + multi) / total, 4) if total else 0.0,
        "unique_match_rate": round(matched / total, 4) if total else 0.0,
        "b3_keys": len(b3_lookup),
        "examples_multi": examples_multi,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

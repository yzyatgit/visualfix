#!/usr/bin/env python3
"""检查 dataset-b2 Parquet schema 与首条样本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import pyarrow.parquet as pq

from yzy.data.parquet_b2_localization import iter_b2_parquet_rows
from yzy.data.parquet_html_repair import discover_parquet_files


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--glob", default="/root/autodl-tmp/zbr/dataset-b2/train/**/*.parquet")
    p.add_argument("-n", type=int, default=3, help="打印前 n 条 gt-xml 摘要")
    args = p.parse_args()

    files = discover_parquet_files(args.glob)
    print(f"files: {len(files)}")
    if not files:
        return 1

    pf = pq.ParquetFile(files[0])
    print(f"schema ({files[0].name}):")
    print(pf.schema_arrow)

    for i, row in enumerate(iter_b2_parquet_rows(files)):
        if i >= args.n:
            break
        print(f"\n--- sample {i} from {row['_source']} ---")
        print("gt_xml:", row["gt_xml"][:300])
        print("depth:", row.get("depth"), "level:", row.get("level"))
        print("propagation:", row.get("propagation"))
        cm = row.get("colour_map")
        if cm:
            s = cm if isinstance(cm, str) else json.dumps(cm, ensure_ascii=False)
            print("colour_map:", s[:200])
        print("image_refer bytes:", len(row["image_refer"]))
        print("image_outline bytes:", len(row["image_outline"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

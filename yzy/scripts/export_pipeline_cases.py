#!/usr/bin/env python3
"""从 B3 validation parquet 导出 pipeline_eval.jsonl case 集。"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from yzy.data.parquet_b3_repair import iter_b3_parquet_rows
from yzy.data.parquet_html_repair import discover_parquet_files


def _png_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _sanitize_json_text(value: str) -> str:
    """Remove Unicode line separators that break JSONL splitlines()."""
    if not value:
        return value
    return value.replace("\u2028", " ").replace("\u2029", " ")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source",
        choices=("b3", "scheme-a"),
        default="b3",
        help="b3=裁图+CSS；scheme-a=完整 html_bug/html_fine+双图（适合 Pipeline）",
    )
    p.add_argument("--glob", default="/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet")
    p.add_argument("--max-cases", type=int, default=50)
    p.add_argument("--out", default="/root/yx/cases/pipeline_eval.jsonl")
    p.add_argument("--html-template", default="/root/yx/cases/default_buggy.html")
    p.add_argument("--seed", type=int, default=42, help="随机种子（shuffle / stratify 可复现）")
    p.add_argument("--shuffle", action="store_true", help="导出前打乱样本顺序")
    p.add_argument(
        "--stratify-type",
        action="store_true",
        help="按 defect_type 分层抽样（每类 ceil(max_cases/4)），再 shuffle",
    )
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    default_html = ""
    tpl = Path(args.html_template)
    if tpl.exists():
        default_html = tpl.read_text(encoding="utf-8")

    files = discover_parquet_files(args.glob)
    lines: list[str] = []
    if args.source == "scheme-a":
        rows: list[dict] = []
        for path in files:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1):
                d = batch.to_pydict()
                defect = str((d.get("type") or [""])[0]).strip()
                rows.append(
                    {
                        "prompt": "页面渲染与参考图不一致，请对照参考图修复。",
                        "code": _sanitize_json_text(d["html_bug"][0]),
                        "screenshots": [_png_b64(d["image_fine"][0])] if d.get("image_fine") else [],
                        "viewport": {"width": 1280, "height": 720},
                        "meta": {
                            "defect_type": defect or None,
                            "source": str(path),
                            "has_gt_html": bool(d.get("html_fine")),
                        },
                    }
                )

        rng = random.Random(args.seed)
        selected: list[dict]
        if args.stratify_type:
            by_type: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                by_type[str(row["meta"].get("defect_type") or "unknown")].append(row)
            per_type = (args.max_cases + len(by_type) - 1) // len(by_type)
            selected = []
            for t in sorted(by_type):
                bucket = list(by_type[t])
                rng.shuffle(bucket)
                selected.extend(bucket[:per_type])
            rng.shuffle(selected)
            selected = selected[: args.max_cases]
        elif args.shuffle:
            selected = list(rows)
            rng.shuffle(selected)
            selected = selected[: args.max_cases]
        else:
            selected = rows[: args.max_cases]

        for idx, row in enumerate(selected):
            case = {"case_id": f"scheme_a_{idx}", **row}
            lines.append(json.dumps(case, ensure_ascii=False))
    for i, row in enumerate(iter_b3_parquet_rows(files)):
        if args.source != "b3":
            break
        if len(lines) >= args.max_cases:
            break
        css = str(row.get("css_snippet") or "")
        code = default_html or f"<!DOCTYPE html><html><head><style>{css}</style></head><body><div>case</div></body></html>"
        case = {
            "case_id": f"b3_val_{i}",
            "prompt": "页面样式与参考不一致，请修复 CSS。",
            "code": code,
            "screenshots": [],
            "viewport": {"width": 1280, "height": 720},
            "meta": {
                "defect_type": row.get("defect_type"),
                "source": row.get("_source"),
                "has_parquet_images": bool(row.get("image_bug") and row.get("image_fine")),
            },
        }
        if row.get("image_fine"):
            case["screenshots"] = [_png_b64(row["image_fine"])]
        lines.append(json.dumps(case, ensure_ascii=False))

    if not lines:
        # fallback synthetic cases for CI / no-data hosts
        for i in range(min(args.max_cases, 5)):
            lines.append(
                json.dumps(
                    {
                        "case_id": f"synthetic_{i}",
                        "prompt": "按钮颜色错误",
                        "code": (
                            "<!DOCTYPE html><html><head><style>"
                            ".btn{background:#ff0000;color:#fff;padding:12px;}"
                            "</style></head><body><button class='btn'>Go</button></body></html>"
                        ),
                        "screenshots": [],
                        "viewport": {"width": 800, "height": 600},
                    },
                    ensure_ascii=False,
                )
            )

    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line + "\n")
    with tmp.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            line = line.rstrip("\n")
            if line:
                json.loads(line)
    tmp.replace(out)
    print(f"written {len(lines)} cases -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

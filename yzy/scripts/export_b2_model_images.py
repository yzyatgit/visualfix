#!/usr/bin/env python3
"""导出 B2 样本在训练管线中的图像阶段（raw / padded / resized）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = Path(__file__).resolve().parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from transformers import AutoProcessor

from b2_image_stages import export_sample_images, row_meta
from yzy.data.parquet_b2_localization import iter_b2_parquet_rows
from yzy.data.parquet_html_repair import discover_parquet_files


def main() -> int:
    p = argparse.ArgumentParser(description="导出 B2 模型输入图像阶段")
    p.add_argument(
        "--glob",
        default="/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet",
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument("--offset", type=int, default=0, help="跳过前 N 条（与 eval 顺序对齐）")
    p.add_argument("--base-model", default="/root/autodl-tmp/yzy/ori_model")
    p.add_argument("--image-max-pixels", type=int, default=262144)
    p.add_argument("--image-min-pixels", type=int, default=None)
    p.add_argument("--indices", default=None, help="逗号分隔样本序号，指定时覆盖 max-samples/offset")
    p.add_argument("--no-resize", action="store_true", help="仅导出 raw/padded，不加载 processor")
    args = p.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    processor = None
    if not args.no_resize:
        processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
        ip = processor.image_processor
        if args.image_max_pixels:
            ip.max_pixels = args.image_max_pixels
        if args.image_min_pixels:
            ip.min_pixels = args.image_min_pixels

    files = discover_parquet_files(args.glob)
    indices: set[int] | None = None
    if args.indices:
        indices = {int(x.strip()) for x in args.indices.split(",") if x.strip()}

    manifest: list[dict] = []
    for i, row in enumerate(iter_b2_parquet_rows(files)):
        if indices is not None:
            if i not in indices:
                continue
        else:
            if i < args.offset:
                continue
            if len(manifest) >= args.max_samples:
                break

        sample_dir = out_root / f"sample_{i:05d}"
        info = export_sample_images(
            sample_idx=i,
            outline_png=row["image_outline"],
            refer_png=row["image_refer"],
            out_dir=sample_dir,
            processor=processor,
            meta=row_meta(row),
        )
        manifest.append(info)
        print(f"exported sample_{i:05d} -> {sample_dir}")

    summary = {
        "glob": args.glob,
        "count": len(manifest),
        "image_max_pixels": args.image_max_pixels,
        "samples": manifest,
    }
    (out_root / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"done: {len(manifest)} samples -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

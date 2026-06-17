#!/usr/bin/env python3
"""统计 Parquet 经 Qwen2.5-VL processor 编码后的 input_ids 长度分位数（与当前 config 训练口径一致）。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
from transformers import AutoProcessor

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from yzy.common.config_loader import load_run_config
from yzy.data.parquet_html_repair import (
    DEFAULT_USER_PROMPT,
    count_parquet_rows,
    discover_parquet_files,
    iter_parquet_rows,
    row_to_messages,
)
from yzy.training.qwen25_vl_collate import _extract_pil_list
from yzy.training.qwen_vl_messages import resolve_message_images_inplace

_PERCENTILES = list(range(50, 100, 5)) + [100]


def _apply_processor_memory_limits(processor, cfg: dict) -> None:
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    size = getattr(ip, "size", None)
    if size is None:
        return
    mx = cfg.get("image_max_pixels")
    if mx is not None:
        mx = int(mx)
        if isinstance(size, dict):
            size["longest_edge"] = mx
        elif hasattr(size, "longest_edge"):
            setattr(size, "longest_edge", mx)
    mn = cfg.get("image_min_pixels")
    if mn is not None:
        mn = int(mn)
        if isinstance(size, dict):
            size["shortest_edge"] = mn
        elif hasattr(size, "shortest_edge"):
            setattr(size, "shortest_edge", mn)


def _trunc(cfg: dict) -> tuple[int | None, int | None]:
    def _o(k: str) -> int | None:
        v = cfg.get(k)
        if v is None or str(v).strip() == "":
            return None
        return int(v)

    tu = _o("truncate_user_html_chars")
    ta = _o("truncate_assistant_html_chars")
    if ta is None:
        ta = tu if tu is not None else 6000
    return tu, ta


def main() -> int:
    logging.basicConfig(level=logging.ERROR)
    ap = argparse.ArgumentParser(description="input_ids 长度分位数")
    ap.add_argument("--config", required=True, help="JSON 配置路径")
    ap.add_argument("--max-rows", type=int, default=0, help="只处理前 N 行（0=全量）")
    ap.add_argument("--parquet-glob", default=None, help="覆盖 config 的 parquet_train_glob")
    args = ap.parse_args()

    cfg = load_run_config(args.config)
    glob_pat = args.parquet_glob or cfg.get("parquet_train_glob")
    if not glob_pat:
        raise SystemExit("需要 parquet_train_glob 或 --parquet-glob")

    files = discover_parquet_files(glob_pat)
    tmpl = str(cfg.get("user_prompt_template", DEFAULT_USER_PROMPT))
    tu, ta = _trunc(cfg)

    processor = AutoProcessor.from_pretrained(cfg["base_model_path"], trust_remote_code=True)
    _apply_processor_memory_limits(processor, cfg)

    lengths: list[int] = []
    err = 0
    lim = args.max_rows if args.max_rows > 0 else None

    for i, row in enumerate(iter_parquet_rows(files)):
        if lim is not None and i >= lim:
            break
        try:
            msgs = row_to_messages(
                html_bug=row["html_bug"],
                html_fine=row["html_fine"],
                image_bug_png=row["image_bug"],
                image_fine_png=row["image_fine"],
                user_prompt_template=tmpl,
                truncate_html_chars=tu,
                truncate_assistant_html_chars=ta,
            )
            msgs2 = resolve_message_images_inplace(msgs)
            text = processor.apply_chat_template(
                msgs2, tokenize=False, add_generation_prompt=False
            )
            enc = processor(
                text=[str(text).strip()],
                images=[_extract_pil_list(msgs2)],
                return_tensors="pt",
                padding=True,
            )
            lengths.append(int(enc["input_ids"].shape[1]))
        except Exception:
            err += 1

    n = len(lengths)
    if n == 0:
        print("无有效样本")
        return 1

    a = np.asarray(lengths, dtype=np.int64)
    print(f"n={n}  fail={err}  parquet_rows~={count_parquet_rows(files)}")
    print(f"min={int(a.min())}  mean={float(a.mean()):.1f}  max={int(a.max())}")
    for p in _PERCENTILES:
        try:
            v = float(np.percentile(a, p, method="linear"))
        except TypeError:
            v = float(np.percentile(a, p, interpolation="linear"))
        print(f"p{p}: {v:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

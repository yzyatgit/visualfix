#!/usr/bin/env python3
"""批量视觉消融：统计换错图后输出/解析是否与正常图相同。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def _run_one(script: str, extra: list[str]) -> dict:
    cmd = [sys.executable, str(_REPO / "scripts" / script), *extra]
    env = {**dict(__import__("os").environ), "PYTHONPATH": str(_REPO)}
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        cwd=str(_REPO),
        env=env,
    )
    out = proc.stdout + proc.stderr
    same_text = "原文相同: True" in out or "原文相同: true" in out
    same_parsed = "解析相同: True" in out or "解析相同: true" in out
    return {
        "exit_code": proc.returncode,
        "same_text": same_text,
        "same_parsed": same_parsed,
        "snippet": out[-400:] if len(out) > 400 else out,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--module", choices=["b2", "b3", "both"], default="both")
    p.add_argument("--adapter-b2", default="/root/autodl-tmp/yzy/finetuned_models/slot_2/lora_adapter")
    p.add_argument("--adapter-b3", default="/root/autodl-tmp/yzy/finetuned_models/slot_3/lora_adapter")
    p.add_argument("--glob-b2", default="/root/autodl-tmp/zbr/dataset-b2/validation/**/*.parquet")
    p.add_argument("--glob-b3", default="/root/autodl-tmp/zbr/dataset-b3/validation/**/*.parquet")
    p.add_argument("--indices", default="0,2,5,10,20,50,100,150,200,300")
    p.add_argument("--wrong-offset", type=int, default=500)
    p.add_argument(
        "--b3-prompt-mode",
        default="vision_only",
        choices=["vision_only", "with_type", "full", "images_only"],
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()

    indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
    records: list[dict] = []

    for idx in indices:
        wrong = idx + args.wrong_offset
        if args.module in ("b2", "both"):
            rec = _run_one(
                "vision_ablation_b2.py",
                [
                    "--adapter",
                    args.adapter_b2,
                    "--glob",
                    args.glob_b2,
                    "--sample-index",
                    str(idx),
                    "--wrong-index",
                    str(wrong),
                ],
            )
            records.append({"module": "B2", "index": idx, "wrong_index": wrong, **rec})
        if args.module in ("b3", "both"):
            rec = _run_one(
                "vision_ablation_b3.py",
                [
                    "--adapter",
                    args.adapter_b3,
                    "--glob",
                    args.glob_b3,
                    "--prompt-mode",
                    args.b3_prompt_mode,
                    "--sample-index",
                    str(idx),
                    "--wrong-bug-index",
                    str(wrong),
                    "--wrong-fine-index",
                    str(wrong + 1000),
                ],
            )
            records.append({"module": "B3", "index": idx, "wrong_index": wrong, **rec})

    def _rate(key: str, mod: str) -> float:
        sub = [r for r in records if r["module"] == mod and r["exit_code"] == 0]
        if not sub:
            return 0.0
        return sum(1 for r in sub if r[key]) / len(sub)

    summary = {
        "indices": indices,
        "wrong_offset": args.wrong_offset,
        "b3_prompt_mode": args.b3_prompt_mode,
        "n_records": len(records),
        "b2_same_parsed_rate": round(_rate("same_parsed", "B2"), 4),
        "b3_same_parsed_rate": round(_rate("same_parsed", "B3"), 4),
        "records": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

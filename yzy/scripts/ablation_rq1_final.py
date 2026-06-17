#!/usr/bin/env python3
"""Track C RQ1-FINAL：合并 API 基线与 Pipeline finetuned Fix Rate。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", required=True)
    args = p.parse_args()
    root = Path(args.out_root)

    api_e2e = _load(root / "rq1_qwen_api_end2end.json")
    api_pipe = _load(root / "rq1_qwen_api_pipeline.json")
    fr = _load(root / "fix_rate_vs_k.json")

    pipeline_k5 = None
    if fr and isinstance(fr.get("curve"), list):
        for row in fr["curve"]:
            if row.get("k") == 5:
                pipeline_k5 = row.get("fix_rate")

    payload = {
        "api_end_to_end": {
            "fix_rate": api_e2e.get("fix_rate") if api_e2e else None,
            "n": api_e2e.get("n") if api_e2e else None,
            "provider": api_e2e.get("provider") if api_e2e else None,
        },
        "api_pipeline": {
            "fix_rate": api_pipe.get("fix_rate") if api_pipe else None,
            "n": api_pipe.get("n") if api_pipe else None,
        },
        "finetuned_pipeline_k5": pipeline_k5,
        "note": "Compare Qwen API vs finetuned Pipeline@K=5 on same case set when available.",
    }
    out = root / "rq1_pipeline_vs_api_final.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

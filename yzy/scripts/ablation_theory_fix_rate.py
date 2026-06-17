#!/usr/bin/env python3
"""Fix Rate 理论表：p_round = p_B2 * p_B3，K 复利。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--p-b2", type=float, default=0.45)
    p.add_argument("--p-b3", type=float, default=0.57)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    p_round = args.p_b2 * args.p_b3
    rows = []
    for k in (1, 2, 3, 4, 5, 10):
        fr = 1 - (1 - p_round) ** k
        rows.append({"k": k, "theory_fix_rate": round(fr, 4)})

    payload = {
        "p_b2": args.p_b2,
        "p_b3": args.p_b3,
        "p_round": round(p_round, 4),
        "p_round_pct": f"{p_round * 100:.1f}%",
        "curve": rows,
        "headline_k5": round(1 - (1 - p_round) ** 5, 4),
        "headline_k5_pct": f"{(1 - (1 - p_round) ** 5) * 100:.1f}%",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""并排对比两次 B2 错例分析（summary + 逐样本翻转）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_records(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[int(r["sample_idx"])] = r
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="对比两次 B2 error analysis")
    p.add_argument("--a-label", required=True)
    p.add_argument("--a-summary", required=True)
    p.add_argument("--a-records", required=True)
    p.add_argument("--b-label", required=True)
    p.add_argument("--b-summary", required=True)
    p.add_argument("--b-records", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    sa = _load_summary(Path(args.a_summary))
    sb = _load_summary(Path(args.b_summary))
    ra = _load_records(Path(args.a_records))
    rb = _load_records(Path(args.b_records))

    keys = sorted(set(ra) | set(rb))
    a_only = [i for i in keys if ra.get(i, {}).get("strict_ok") and not rb.get(i, {}).get("strict_ok")]
    b_only = [i for i in keys if rb.get(i, {}).get("strict_ok") and not ra.get(i, {}).get("strict_ok")]
    both_ok = sum(1 for i in keys if ra.get(i, {}).get("strict_ok") and rb.get(i, {}).get("strict_ok"))
    both_bad = sum(1 for i in keys if not ra.get(i, {}).get("strict_ok") and not rb.get(i, {}).get("strict_ok"))

    def abort_rate(recs: dict[int, dict]) -> float:
        n = len(recs)
        if not n:
            return 0.0
        return sum(1 for r in recs.values() if r.get("pred_drill") == "abort") / n

    def bucket_compare(key: str) -> dict:
        ba = sa.get(key, {})
        bb = sb.get(key, {})
        all_k = sorted(set(ba) | set(bb), key=lambda x: (x == "None", x))
        rows = {}
        for k in all_k:
            va = ba.get(k, {})
            vb = bb.get(k, {})
            rows[k] = {
                args.a_label: {
                    "n": va.get("n", 0),
                    "strict_acc": va.get("strict_acc"),
                    "colour_acc": va.get("colour_acc"),
                    "drill_acc": va.get("drill_acc"),
                },
                args.b_label: {
                    "n": vb.get("n", 0),
                    "strict_acc": vb.get("strict_acc"),
                    "colour_acc": vb.get("colour_acc"),
                    "drill_acc": vb.get("drill_acc"),
                },
            }
        return rows

    report = {
        "a": {"label": args.a_label, "overall": sa.get("overall"), "adapter": sa.get("adapter")},
        "b": {"label": args.b_label, "overall": sb.get("overall"), "adapter": sb.get("adapter")},
        "per_sample": {
            "n": len(keys),
            "both_ok": both_ok,
            "both_bad": both_bad,
            "a_only_ok": a_only,
            "b_only_ok": b_only,
        },
        "abort_rate": {args.a_label: abort_rate(ra), args.b_label: abort_rate(rb)},
        "by_n_colours": bucket_compare("by_n_colours"),
        "by_depth": bucket_compare("by_depth"),
        "by_propagation": bucket_compare("by_propagation"),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    oa = sa.get("overall", {})
    ob = sb.get("overall", {})
    print(f"=== overall ({len(keys)} samples) ===")
    for metric in ("strict_acc", "colour_acc", "drill_acc"):
        a = oa.get(metric, 0)
        b = ob.get(metric, 0)
        print(f"{metric}: {args.a_label}={a:.1%}  {args.b_label}={b:.1%}  delta={b-a:+.1%}")
    print(f"abort_rate: {args.a_label}={report['abort_rate'][args.a_label]:.1%}  {args.b_label}={report['abort_rate'][args.b_label]:.1%}")
    print(f"both_ok={both_ok} both_bad={both_bad} {args.a_label}_only={len(a_only)} {args.b_label}_only={len(b_only)}")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

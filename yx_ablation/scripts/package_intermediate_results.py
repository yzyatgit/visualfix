#!/usr/bin/env python3
"""Package read-only intermediate results from a running batch_pipeline_eval out-dir."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_records(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_cases(path: Path) -> dict[str, dict]:
    cases: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cases[row["case_id"]] = row
    return cases


def _fix_rate(rows: list[dict], *, k: int | None = None) -> dict:
    sub = [r for r in rows if r.get("strategy") == "pipeline" and not r.get("error")]
    if k is not None:
        sub = [r for r in sub if r.get("k") == k]
    n = len(sub)
    fixed = sum(1 for r in sub if r.get("fixed"))
    return {
        "n": n,
        "fixed": fixed,
        "fix_rate": round(fixed / n, 4) if n else 0.0,
        "fix_rate_pct": round(100 * fixed / n, 1) if n else 0.0,
    }


def _timing_summary(rows: list[dict], k_values: list[int]) -> dict:
    all_secs = [float(r["elapsed_sec"]) for r in rows if "elapsed_sec" in r]
    by_k: dict[str, dict] = {}
    for k in k_values:
        secs = [float(r["elapsed_sec"]) for r in rows if r.get("k") == k and "elapsed_sec" in r]
        by_k[str(k)] = {
            "n": len(secs),
            "total_sec": round(sum(secs), 1),
            "mean_sec": round(sum(secs) / len(secs), 1) if secs else 0.0,
            "median_sec": round(sorted(secs)[len(secs) // 2], 1) if secs else 0.0,
        }
    return {
        "overall": {
            "n": len(all_secs),
            "total_sec": round(sum(all_secs), 1),
            "mean_sec": round(sum(all_secs) / len(all_secs), 1) if all_secs else 0.0,
        },
        "by_k": by_k,
    }


def _block_complete(rows: list[dict], block_index: int) -> bool:
    return sum(1 for r in rows if r.get("block_index") == block_index) >= 60


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_ppt_markdown(
    *,
    label: str,
    source_dir: Path,
    max_block: int,
    n_cases: int,
    k_values: list[int],
    records: list[dict],
    cases: dict[str, dict],
    errors: list[dict],
) -> str:
    curve = [{"k": k, **_fix_rate(records, k=k)} for k in k_values]
    by_block: list[str] = []
    for b in range(max_block + 1):
        sub = [r for r in records if r.get("block_index") == b]
        k10 = _fix_rate(sub, k=10)
        by_block.append(f"| {b} | {len(sub)}/60 | {k10['fixed']}/{k10['n']} | {k10['fix_rate_pct']}% |")

    by_type: list[str] = []
    type_rows: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("k") != 10 or r.get("error"):
            continue
        meta = cases.get(r["case_id"], {}).get("meta", {})
        type_rows[str(meta.get("defect_type") or "unknown")].append(r)
    for t in sorted(type_rows):
        stat = _fix_rate(type_rows[t])
        by_type.append(f"| {t} | {stat['fixed']}/{stat['n']} | {stat['fix_rate_pct']}% |")

    fixed_cases = len({r["case_id"] for r in records if r.get("fixed")})
    seen_cases = len({r["case_id"] for r in records})

    lines = [
        f"# Pipeline 中间结果（PPT 素材）",
        "",
        f"- **标签**: {label}",
        f"- **来源**: `{source_dir}`",
        f"- **打包时间**: {_utc_now()}",
        f"- **覆盖范围**: block 0–{max_block}（{seen_cases}/{n_cases} cases，{len(records)} runs）",
        f"- **说明**: 实验仍在进行，此为阶段性快照，非最终结果",
        "",
        "## Fix Rate@K（run 级）",
        "",
        "| K | fixed | runs | Fix Rate |",
        "|---|-------|------|----------|",
    ]
    for item in curve:
        lines.append(f"| {item['k']} | {item['fixed']} | {item['n']} | **{item['fix_rate_pct']}%** |")

    lines += [
        "",
        f"- 至少修成功过 1 次的 case：**{fixed_cases}/{seen_cases}**（{round(100*fixed_cases/seen_cases,1) if seen_cases else 0}%）",
        f"- error runs：**{len(errors)}**",
        "",
        "## 按块（K=10）",
        "",
        "| block | 进度 | K=10 fixed | rate |",
        "|-------|------|------------|------|",
        *by_block,
        "",
        "## 按缺陷类型（K=10）",
        "",
        "| defect_type | fixed | rate |",
        "|-------------|-------|------|",
        *by_type,
        "",
        "## PPT 建议图表",
        "",
        "1. **折线图**：`fix_rate_curve.json` → K vs Fix Rate",
        "2. **柱状图**：`by_defect_type.csv` → 四类缺陷修复率",
        "3. **堆叠/分组柱**：`by_block.csv` → 各块 K=1/5/10",
        "",
        "## 注意事项",
        "",
        "- 块内类型未分层，块间差异含组成效应 + 小样本方差",
        "- error run 不计入 fix_rate 分母",
        "- 全量 600 runs 完成后需用最终 `results.json` 替换本快照",
    ]
    if errors:
        lines += ["", "## Error 记录", ""]
        for e in errors:
            lines.append(f"- `{e['case_id']}` K={e['k']}: {e.get('error', '')[:80]}")
    return "\n".join(lines) + "\n"


def package_intermediate(
    *,
    out_dir: Path,
    cases_path: Path,
    package_dir: Path,
    max_block: int,
    label: str,
    make_tarball: bool,
) -> dict:
    records_path = out_dir / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"missing {records_path}")

    all_records = _load_records(records_path)
    if not _block_complete(all_records, max_block):
        have = sum(1 for r in all_records if r.get("block_index") == max_block)
        raise RuntimeError(f"block {max_block} not complete yet ({have}/60)")

    records = [r for r in all_records if r.get("block_index") is not None and r["block_index"] <= max_block]
    cases = _load_cases(cases_path)
    k_values = sorted({int(r["k"]) for r in records if r.get("k") is not None})
    n_cases = (max_block + 1) * 20
    errors = [r for r in records if r.get("error")]

    package_dir.mkdir(parents=True, exist_ok=True)

    curve = [{"k": k, **_fix_rate(records, k=k)} for k in k_values]
    summary = {
        "status": "intermediate",
        "label": label,
        "packaged_at": _utc_now(),
        "source_dir": str(out_dir),
        "max_block": max_block,
        "n_cases": n_cases,
        "done_runs": len(records),
        "expected_runs_at_scope": (max_block + 1) * 60,
        "k_values": k_values,
        "fix_rate_curve": curve,
        "cases_fixed_at_least_once": len({r["case_id"] for r in records if r.get("fixed")}),
        "unique_cases": len({r["case_id"] for r in records}),
        "error_runs": len(errors),
        "errors": [
            {"case_id": e["case_id"], "k": e["k"], "error": e.get("error")}
            for e in errors
        ],
        "timing": _timing_summary(records, k_values),
    }

    by_block_rows: list[dict] = []
    for b in range(max_block + 1):
        sub = [r for r in records if r.get("block_index") == b]
        row = {"block": b, "runs": len(sub), "fixed_total": sum(1 for r in sub if r.get("fixed"))}
        for k in k_values:
            stat = _fix_rate(sub, k=k)
            row[f"k{k}_fixed"] = stat["fixed"]
            row[f"k{k}_n"] = stat["n"]
            row[f"k{k}_rate"] = stat["fix_rate"]
        by_block_rows.append(row)

    by_type_rows: list[dict] = []
    for k in k_values:
        for defect_type in sorted({str(cases[c]["meta"].get("defect_type") or "unknown") for c in cases}):
            sub = [
                r
                for r in records
                if r.get("k") == k
                and not r.get("error")
                and str(cases.get(r["case_id"], {}).get("meta", {}).get("defect_type") or "unknown") == defect_type
            ]
            if not sub:
                continue
            stat = _fix_rate(sub)
            by_type_rows.append(
                {
                    "defect_type": defect_type,
                    "k": k,
                    "fixed": stat["fixed"],
                    "n": stat["n"],
                    "fix_rate": stat["fix_rate"],
                    "fix_rate_pct": stat["fix_rate_pct"],
                }
            )

    (package_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (package_dir / "fix_rate_curve.json").write_text(
        json.dumps({"curve": curve, "scope": f"blocks_0_{max_block}"}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (package_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    (package_dir / "README_PPT.md").write_text(
        _build_ppt_markdown(
            label=label,
            source_dir=out_dir,
            max_block=max_block,
            n_cases=n_cases,
            k_values=k_values,
            records=records,
            cases=cases,
            errors=errors,
        ),
        encoding="utf-8",
    )

    block_fields = ["block", "runs", "fixed_total"] + [
        f for k in k_values for f in (f"k{k}_fixed", f"k{k}_n", f"k{k}_rate")
    ]
    _write_csv(package_dir / "by_block.csv", block_fields, by_block_rows)
    _write_csv(package_dir / "by_defect_type.csv", ["defect_type", "k", "fixed", "n", "fix_rate", "fix_rate_pct"], by_type_rows)

    config_src = out_dir / "progress.json"
    if config_src.exists():
        shutil.copy2(config_src, package_dir / "progress_snapshot.json")

    tarball = None
    if make_tarball:
        tarball = package_dir.with_suffix(".tar.gz")
        with tarfile.open(tarball, "w:gz") as tar:
            tar.add(package_dir, arcname=package_dir.name)
        summary["tarball"] = str(tarball)

    summary["package_dir"] = str(package_dir)
    (package_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Package intermediate batch eval results (read-only).")
    p.add_argument("--out-dir", type=Path, required=True, help="Running experiment output directory")
    p.add_argument("--cases", type=Path, default=Path("/root/yx/cases/pipeline_eval_a_test.jsonl"))
    p.add_argument("--max-block", type=int, default=5, help="Include blocks 0..N (inclusive)")
    p.add_argument("--package-dir", type=Path, default=None, help="Output package directory")
    p.add_argument("--label", default="a_test_blocks0-5_interim")
    p.add_argument("--tarball", action="store_true", help="Also create .tar.gz")
    p.add_argument("--wait", action="store_true", help="Poll until target block completes")
    p.add_argument("--poll-sec", type=int, default=120)
    args = p.parse_args()

    out_dir = args.out_dir.resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    package_dir = (args.package_dir or out_dir.parent / f"{out_dir.name}_interim_b{args.max_block}_{stamp}").resolve()

    if args.wait:
        import time

        records_path = out_dir / "records.jsonl"
        while True:
            if records_path.exists():
                rows = _load_records(records_path)
                if _block_complete(rows, args.max_block):
                    break
                have = sum(1 for r in rows if r.get("block_index") == args.max_block)
                print(f"[wait] block {args.max_block}: {have}/60")
            else:
                print("[wait] records.jsonl not found yet")
            time.sleep(args.poll_sec)

    summary = package_intermediate(
        out_dir=out_dir,
        cases_path=args.cases,
        package_dir=package_dir,
        max_block=args.max_block,
        label=args.label,
        make_tarball=args.tarball,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

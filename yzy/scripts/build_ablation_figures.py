#!/usr/bin/env python3
"""从 ablation_study 产物自动绘制报告用图表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

for _fam in ("Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"):
    try:
        plt.rcParams["font.sans-serif"] = [_fam, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        pass


def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _plot_fix_rate_vs_k(out_root: Path, fig_dir: Path) -> str | None:
    data = _load_json(out_root / "fix_rate_vs_k.json")
    theory = _load_json(out_root / "fix_rate_theory_table.json") or _load_json(
        out_root / "fix_rate_theory_vs_actual.json"
    )
    if not data or not isinstance(data, dict):
        return None
    curve = data.get("curve", [])
    if not curve:
        return None

    ks = [c["k"] for c in curve]
    actual = [c["fix_rate"] for c in curve]
    theory_pts = []
    if isinstance(theory, dict):
        if "curve" in theory:
            tmap = {t["k"]: t["theory_fix_rate"] for t in theory["curve"]}
        elif "theory_vs_actual" in theory:
            tmap = {t["k"]: t["theory"] for t in theory["theory_vs_actual"]}
        else:
            p = theory.get("p_round") or (theory.get("theory", {}).get("p_round"))
            tmap = {k: 1 - (1 - p) ** k for k in ks} if p else {}
        theory_pts = [tmap.get(k, 0) for k in ks]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, actual, "o-", label="Pipeline actual", linewidth=2)
    if theory_pts:
        ax.plot(ks, theory_pts, "s--", label="Theory (p_B2×p_B3)", linewidth=1.5)
    ax.set_xlabel("Max iterations K")
    ax.set_ylabel("Fix Rate")
    ax.set_title("Fix Rate vs K (FR-L2)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    out = fig_dir / "fix_rate_vs_k.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out.name


def _plot_rq3_bar(out_root: Path, fig_dir: Path) -> str | None:
    data = _load_json(out_root / "rq3_zeroshot_vs_finetuned.json")
    if not data or not data.get("entries"):
        # fallback: scan task summaries
        entries = []
        for p in (out_root / "tasks").glob("*/summary.json"):
            s = _load_json(p)
            if not isinstance(s, dict):
                continue
            overall = s.get("overall", s)
            entries.append(
                {
                    "task_id": p.parent.name,
                    "strict_acc": overall.get("strict_acc"),
                    "zeroshot": s.get("zeroshot", False),
                }
            )
        if not entries:
            return None
        data = {"entries": entries}

    labels = []
    vals = []
    for e in data["entries"]:
        acc = e.get("strict_acc")
        if acc is None:
            continue
        labels.append(f"{e.get('module', '?')}\n{e.get('group', e['task_id'])}")
        vals.append(float(acc))

    if not vals:
        return None

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(vals)), vals, color=["#4c78a8" if "zero" in lb.lower() or "zeroshot" in lb.lower() else "#f58518" for lb in labels])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Strict accuracy")
    ax.set_title("RQ3: Zero-shot vs Finetuned")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    out = fig_dir / "rq3_zeroshot_vs_finetuned.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out.name


def _plot_stratified(out_root: Path, fig_dir: Path, task_id: str, key: str, title: str, fname: str) -> str | None:
    p = out_root / "tasks" / task_id / "summary.json"
    data = _load_json(p)
    if not isinstance(data, dict):
        return None
    bucket = data.get(key, {})
    if not bucket:
        return None
    labels, vals = [], []
    for k, v in bucket.items():
        if isinstance(v, dict) and "strict_acc" in v:
            labels.append(str(k))
            vals.append(float(v["strict_acc"]))
    if not vals:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, vals, color="#72b7b2")
    ax.set_ylabel("Strict accuracy")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    out = fig_dir / fname
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out.name


def _plot_theory_vs_actual(out_root: Path, fig_dir: Path) -> str | None:
    data = _load_json(out_root / "fix_rate_theory_vs_actual.json")
    if not data or not data.get("theory_vs_actual"):
        return None
    rows = data["theory_vs_actual"]
    labels = [f"K={r['k']}" for r in rows]
    actual = [r["actual"] for r in rows]
    theory = [r["theory"] for r in rows]
    x = range(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - w / 2 for i in x], theory, w, label="Theory")
    ax.bar([i + w / 2 for i in x], actual, w, label="Actual")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Fix Rate")
    ax.set_title("Theory vs Actual Fix Rate")
    ax.legend()
    ax.set_ylim(0, 1.05)
    out = fig_dir / "fix_rate_theory_vs_actual.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out.name


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", default="/root/autodl-tmp/yzy/outputs/ablation_study")
    args = p.parse_args()
    out_root = Path(args.out_root)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    plots = [
        ("fix_rate_vs_k.png", _plot_fix_rate_vs_k(out_root, fig_dir)),
        ("rq3_zeroshot_vs_finetuned.png", _plot_rq3_bar(out_root, fig_dir)),
        ("fix_rate_theory_vs_actual.png", _plot_theory_vs_actual(out_root, fig_dir)),
        ("b2_stratified_propagation.png", _plot_stratified(out_root, fig_dir, "B1_b2_stratified", "by_propagation", "B2 by propagation (test)", "b2_stratified_propagation.png")),
        ("b2_stratified_n_colours.png", _plot_stratified(out_root, fig_dir, "B1_b2_stratified", "by_n_colours", "B2 by n_colours (test)", "b2_stratified_n_colours.png")),
        ("b2_stratified_depth.png", _plot_stratified(out_root, fig_dir, "B1_b2_stratified", "by_depth", "B2 by depth (test)", "b2_stratified_depth.png")),
        ("b2_val_stratified_propagation.png", _plot_stratified(out_root, fig_dir, "B1b_b2_validation", "by_propagation", "B2 by propagation (val)", "b2_val_stratified_propagation.png")),
        ("b3_field_breakdown.png", _plot_stratified(out_root, fig_dir, "B2_b3_stratified", "by_defect_type", "B3 by defect_type (test)", "b3_field_breakdown.png")),
        ("b3_val_n_candidates.png", _plot_stratified(out_root, fig_dir, "B2b_b3_validation", "by_n_candidates", "B3 by n_candidates (val)", "b3_val_n_candidates.png")),
        ("b3_no_constrain_property.png", _plot_stratified(out_root, fig_dir, "B3_A4_no_constrain_property", "by_defect_type", "B3 no constrain property", "b3_no_constrain_property.png")),
        ("b3_with_candidates.png", _plot_stratified(out_root, fig_dir, "B3_A3_prompt_candidates", "by_n_candidates", "B3 with candidates prompt", "b3_with_candidates.png")),
    ]
    for fname, created in plots:
        if created:
            manifest.append({"file": created, "latex_label": f"fig:{Path(created).stem}"})

    (fig_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"figures: {len(manifest)} -> {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

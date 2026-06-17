#!/usr/bin/env python3
"""从 train.log 绘制 CE vs strict 双曲线对比图（B3 主图，B2 辅图）。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文标签：优先 Noto / 文泉驿
for _fam in ("Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "DejaVu Sans"):
    try:
        plt.rcParams["font.sans-serif"] = [_fam, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        pass


def _parse_ce(text: str) -> list[float]:
    return [float(m.group(1)) for m in re.finditer(r"\{'eval_loss': '([0-9.]+)'", text)]


def _parse_b3_strict(text: str) -> list[tuple[int, float, float, float, float]]:
    pts: list[tuple[int, float, float, float, float]] = []
    for m in re.finditer(
        r"(\d+)/12355.*?b3 repair eval \(n=200.*?strict=([0-9.]+).*?property=([0-9.]+).*?old=([0-9.]+).*?new=([0-9.]+)",
        text,
        re.S,
    ):
        pts.append(
            (
                int(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
                float(m.group(4)),
                float(m.group(5)),
            )
        )
    return pts


def _parse_b2_strict(text: str) -> list[tuple[int, float, float, float]]:
    pts: list[tuple[int, float, float, float]] = []
    for m in re.finditer(
        r"(\d+)/15679.*?strict=([0-9.]+).*?colour=([0-9.]+).*?drill=([0-9.]+)",
        text,
        re.S,
    ):
        pts.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return pts


def _ce_steps(ce: list[float], eval_steps: int = 100) -> list[int]:
    return [eval_steps * (i + 1) for i in range(len(ce))]


def plot_b3(log_path: Path, out_path: Path) -> None:
    text = log_path.read_text(errors="replace")
    ce = _parse_ce(text)
    strict_pts = _parse_b3_strict(text)
    if not ce or not strict_pts:
        raise RuntimeError(f"insufficient B3 data in {log_path}")

    ce_steps = _ce_steps(ce)
    s_steps = [p[0] for p in strict_pts]
    strict = [p[1] * 100 for p in strict_pts]
    prop = [p[2] * 100 for p in strict_pts]
    new_v = [p[4] * 100 for p in strict_pts]

    fig, ax1 = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    ax2 = ax1.twinx()

    ax1.plot(ce_steps, ce, "o-", color="#4C72B0", linewidth=2, markersize=5, label="eval_loss (CE, teacher-forcing)")
    ax2.plot(s_steps, strict, "s-", color="#C44E52", linewidth=2.2, markersize=6, label="strict (生成, %)")
    ax2.plot(s_steps, prop, "^--", color="#55A868", linewidth=1.5, markersize=5, alpha=0.85, label="property (生成, %)")
    ax2.plot(s_steps, new_v, "v--", color="#DD8452", linewidth=1.5, markersize=5, alpha=0.85, label="new_value (生成, %)")

    if any(s == 300 for s in s_steps):
        ax2.axvline(300, color="#888888", linestyle=":", linewidth=1.2)
        ax2.annotate(
            "best @300\nstrict=46.5%",
            xy=(300, 46.5),
            xytext=(380, 58),
            fontsize=9,
            arrowprops=dict(arrowstyle="->", color="#666666"),
        )

    ax1.set_xlabel("Training step")
    ax1.set_ylabel("eval_loss (teacher-forcing)", color="#4C72B0")
    ax2.set_ylabel("Generative metrics (%)", color="#C44E52")
    ax1.set_title("B3-v0: CE flat/low while strict & new_value collapse after step 300")
    ax1.grid(True, alpha=0.25)
    ax1.set_xlim(0, max(max(ce_steps), max(s_steps)) + 50)
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path)


def plot_b2(log_path: Path, out_path: Path) -> None:
    text = log_path.read_text(errors="replace")
    ce = _parse_ce(text)
    strict_pts = _parse_b2_strict(text)
    if not ce or not strict_pts:
        raise RuntimeError(f"insufficient B2 data in {log_path}")

    ce_steps = _ce_steps(ce)
    # CE 记录次数可能少于 strict（训练更长）；对齐展示前 min 段
    n = min(len(ce_steps), len(strict_pts))
    ce_steps = ce_steps[:n]
    ce = ce[:n]
    strict_pts = strict_pts[:n]

    s_steps = [p[0] for p in strict_pts]
    strict = [p[1] * 100 for p in strict_pts]
    colour = [p[2] * 100 for p in strict_pts]
    drill = [p[3] * 100 for p in strict_pts]

    fig, ax1 = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    ax2 = ax1.twinx()

    ax1.plot(ce_steps, ce, "o-", color="#4C72B0", linewidth=2, markersize=4, label="eval_loss (CE)")
    ax2.plot(s_steps, strict, "s-", color="#C44E52", linewidth=2, markersize=5, label="strict (生成, %)")
    ax2.plot(s_steps, colour, "^--", color="#55A868", linewidth=1.2, markersize=4, alpha=0.8, label="colour (%)")
    ax2.plot(s_steps, drill, "v--", color="#DD8452", linewidth=1.2, markersize=4, alpha=0.8, label="drill (%)")

    peak_step = s_steps[strict.index(max(strict))]
    ax2.axvline(peak_step, color="#888888", linestyle=":", linewidth=1.2)
    ax2.annotate(
        f"peak @{peak_step}\nstrict={max(strict):.1f}%",
        xy=(peak_step, max(strict)),
        xytext=(peak_step + 400, max(strict) - 8),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="#666666"),
    )

    ax1.set_xlabel("Training step")
    ax1.set_ylabel("eval_loss (teacher-forcing)", color="#4C72B0")
    ax2.set_ylabel("Generative metrics (%)", color="#C44E52")
    ax1.set_title("B2 no_type: CE and strict diverge — peak strict @1500, not later")
    ax1.grid(True, alpha=0.25)
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="/root/yzy/docs/course_report/figures")
    p.add_argument(
        "--b3-log",
        default="/root/autodl-tmp/yzy/outputs/lora_b3/train.log",
    )
    p.add_argument(
        "--b2-log",
        default="/root/autodl-tmp/yzy/outputs/lora_b2_no_type/train.log",
    )
    args = p.parse_args()
    out = Path(args.out_dir)
    plot_b3(Path(args.b3_log), out / "curve_b3_ce_vs_strict.png")
    plot_b2(Path(args.b2_log), out / "curve_b2_ce_vs_strict.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

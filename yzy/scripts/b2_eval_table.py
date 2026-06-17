#!/usr/bin/env python3
"""从 train.log / wandb output.log 汇总 B2 eval 分项表格。

用法（任选其一）：

  # 本地日志文件
  python scripts/b2_eval_table.py --log /root/autodl-tmp/yzy/outputs/lora_b2/train.log

  # 从训练机拉日志再汇总（在 bjb2 开发机上）
  ssh -p 31920 root@connect.bjb1.seetacloud.com \\
    'grep -E "b2 localization eval|/[0-9]+.*b2 localization eval" /root/autodl-tmp/yzy/outputs/lora_b2/train.log' \\
    | python3 /root/yzy/scripts/b2_eval_table.py

  # 同时带上 eval_loss（wandb output.log）
  python scripts/b2_eval_table.py \\
    --log /root/autodl-tmp/yzy/outputs/lora_b2/train.log \\
    --loss-log /root/yzy/lora_b2/wandb/run-*/files/output.log
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class B2EvalRow:
    step: int
    n: int
    strict: float
    parse: float
    colour: float
    drill: float
    type_acc: float | None
    eval_loss: float | None = None


EVAL_FULL = re.compile(
    r"(\d+)/\d+.*?b2 localization eval \(n=(\d+)\): "
    r"strict=([\d.]+) parse=([\d.]+) colour=([\d.]+) drill=([\d.]+) type=([\d.]+)"
)
EVAL_NO_TYPE = re.compile(
    r"(\d+)/\d+.*?b2 localization eval \(n=(\d+), no defect-type(?:, colour-constrained)?\): "
    r"strict=([\d.]+) parse=([\d.]+) colour=([\d.]+) drill=([\d.]+)"
)
EVAL_METRICS_ONLY = re.compile(
    r"b2 localization eval \(n=(\d+)\): "
    r"strict=([\d.]+) parse=([\d.]+) colour=([\d.]+) drill=([\d.]+) type=([\d.]+)"
)
EVAL_METRICS_NO_TYPE = re.compile(
    r"b2 localization eval \(n=(\d+), no defect-type(?:, colour-constrained)?\): "
    r"strict=([\d.]+) parse=([\d.]+) colour=([\d.]+) drill=([\d.]+)"
)
STEP_HINT = re.compile(r"(\d+)/\d+")
LOSS_RE = re.compile(r"'eval_loss':\s*'([\d.]+)'")


def _parse_text(text: str) -> list[B2EvalRow]:
    rows: list[B2EvalRow] = []
    last_step = 0
    for raw_line in text.splitlines():
        line = raw_line.replace("\r", "")
        m_step = STEP_HINT.search(line)
        if m_step:
            last_step = int(m_step.group(1))

        m = EVAL_FULL.search(line)
        if m:
            rows.append(
                B2EvalRow(
                    step=int(m.group(1)),
                    n=int(m.group(2)),
                    strict=float(m.group(3)),
                    parse=float(m.group(4)),
                    colour=float(m.group(5)),
                    drill=float(m.group(6)),
                    type_acc=float(m.group(7)),
                )
            )
            continue

        m = EVAL_NO_TYPE.search(line)
        if m:
            rows.append(
                B2EvalRow(
                    step=int(m.group(1)),
                    n=int(m.group(2)),
                    strict=float(m.group(3)),
                    parse=float(m.group(4)),
                    colour=float(m.group(5)),
                    drill=float(m.group(6)),
                    type_acc=None,
                )
            )
            continue

        m = EVAL_METRICS_ONLY.search(line)
        if m:
            rows.append(
                B2EvalRow(
                    step=last_step,
                    n=int(m.group(1)),
                    strict=float(m.group(2)),
                    parse=float(m.group(3)),
                    colour=float(m.group(4)),
                    drill=float(m.group(5)),
                    type_acc=float(m.group(6)),
                )
            )
            continue

        m = EVAL_METRICS_NO_TYPE.search(line)
        if m:
            rows.append(
                B2EvalRow(
                    step=last_step,
                    n=int(m.group(1)),
                    strict=float(m.group(2)),
                    parse=float(m.group(3)),
                    colour=float(m.group(4)),
                    drill=float(m.group(5)),
                    type_acc=None,
                )
            )
    return rows


def _parse_losses(text: str) -> list[float]:
    return [float(m.group(1)) for m in LOSS_RE.finditer(text)]


def _fill_missing_steps(rows: list[B2EvalRow], eval_steps: int | None) -> None:
    if not eval_steps or eval_steps <= 0:
        return
    idx = 0
    for row in rows:
        if row.step <= 0:
            idx += 1
            row.step = idx * int(eval_steps)


def _dedupe_by_step(rows: list[B2EvalRow]) -> list[B2EvalRow]:
    by_step: dict[int, B2EvalRow] = {}
    for row in rows:
        if row.step <= 0:
            continue
        by_step[row.step] = row
    return [by_step[k] for k in sorted(by_step)]


def _attach_losses(rows: list[B2EvalRow], losses: list[float]) -> None:
    if not losses:
        return
    if len(losses) != len(rows):
        sys.stderr.write(
            f"警告: eval_loss 条数 ({len(losses)}) 与 b2 eval 条数 ({len(rows)}) 不一致，按顺序对齐前 min 条\n"
        )
    for row, loss in zip(rows, losses):
        row.eval_loss = loss


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _print_table(rows: list[B2EvalRow], *, markdown: bool) -> None:
    if not rows:
        print("未解析到任何 b2 localization eval 记录。", file=sys.stderr)
        raise SystemExit(1)

    has_type = any(r.type_acc is not None for r in rows)
    has_loss = any(r.eval_loss is not None for r in rows)
    best = max(rows, key=lambda r: r.strict)

    headers = ["step", "strict", "parse", "colour", "drill"]
    if has_type:
        headers.append("type")
    if has_loss:
        headers.append("eval_loss")
    headers.append("n")

    def fmt_row(r: B2EvalRow) -> list[str]:
        cells = [
            str(r.step),
            _pct(r.strict) + (" ★" if r.step == best.step else ""),
            _pct(r.parse),
            _pct(r.colour),
            _pct(r.drill),
        ]
        if has_type:
            cells.append("—" if r.type_acc is None else _pct(r.type_acc))
        if has_loss:
            cells.append("—" if r.eval_loss is None else f"{r.eval_loss:.4f}")
        cells.append(str(r.n))
        return cells

    widths = [len(h) for h in headers]
    body = [fmt_row(r) for r in rows]
    for cells in body:
        for i, c in enumerate(cells):
            widths[i] = max(widths[i], len(c))

    def join_row(cells: list[str]) -> str:
        return " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells))

    sep = "-+-".join("-" * w for w in widths)

    if markdown:
        print("| " + join_row(headers) + " |")
        print("| " + sep + " |")
        for cells in body:
            print("| " + join_row(cells) + " |")
    else:
        print(join_row(headers))
        print(sep)
        for cells in body:
            print(join_row(cells))

    print(
        f"\n共 {len(rows)} 次 eval；best strict = {_pct(best.strict)} @ step {best.step}",
        file=sys.stderr,
    )


def _read_path(path: str) -> str:
    paths = sorted(glob.glob(path))
    if not paths:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(path)
        return p.read_text(encoding="utf-8", errors="replace")
    chunks: list[str] = []
    for fp in paths:
        chunks.append(Path(fp).read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def main() -> int:
    p = argparse.ArgumentParser(description="汇总 B2 localization eval 分项表格")
    p.add_argument("--log", help="train.log 路径；省略则从 stdin 读取")
    p.add_argument("--loss-log", help="可选，wandb files/output.log（用于 eval_loss 列）")
    p.add_argument("--markdown", action="store_true", help="输出 Markdown 表格")
    p.add_argument(
        "--eval-steps",
        type=int,
        default=100,
        help="日志行无 step 时按出现顺序 × eval_steps 推断（默认 100）",
    )
    args = p.parse_args()

    if args.log:
        text = _read_path(args.log)
    else:
        text = sys.stdin.read()

    rows = _parse_text(text)
    _fill_missing_steps(rows, args.eval_steps)
    rows = _dedupe_by_step(rows)

    if args.loss_log:
        losses = _parse_losses(_read_path(args.loss_log))
        _attach_losses(rows, losses)

    _print_table(rows, markdown=args.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""line_fix 任务结构化评测（整行替换 + 行号必须完全一致）。"""

from __future__ import annotations

from typing import Any

from ..data.parquet_html_repair import parse_fix_plan


def _norm_type(t: str | None) -> str:
    return str(t or "").strip()


def _norm_line_fix_lines(lines: list[str]) -> list[str]:
    return [str(x).strip() for x in lines]


def parsed_plan_valid(plan: dict[str, Any]) -> bool:
    """能否作为可执行的修复方案（可解析且结构完整）。"""
    if not _norm_type(plan.get("type")):
        return False
    nums = plan.get("line_num") or []
    fixes = plan.get("line_fix") or []
    if not nums or not fixes or len(nums) != len(fixes):
        return False
    return True


def compare_parsed_plans(gold: dict[str, Any], pred: dict[str, Any]) -> dict[str, bool]:
    """比较已解析的 gold / pred（用于 strict 与分解指标）。"""
    pred_ok = parsed_plan_valid(pred)
    gold_ok = parsed_plan_valid(gold)
    out = {
        "parse_ok": pred_ok,
        "type_ok": False,
        "line_num_ok": False,
        "line_fix_ok": False,
        "strict_ok": False,
    }
    if not pred_ok or not gold_ok:
        return out
    out["type_ok"] = _norm_type(gold.get("type")) == _norm_type(pred.get("type"))
    out["line_num_ok"] = list(gold["line_num"]) == list(pred["line_num"])
    g_fix = _norm_line_fix_lines(list(gold["line_fix"]))
    p_fix = _norm_line_fix_lines(list(pred["line_fix"]))
    out["line_fix_ok"] = g_fix == p_fix
    out["strict_ok"] = out["type_ok"] and out["line_num_ok"] and out["line_fix_ok"]
    return out


def compare_fix_plan_text(pred_text: str, gold_text: str) -> dict[str, bool]:
    """比较模型输出文本与标签 assistant 文本。"""
    return compare_parsed_plans(parse_fix_plan(gold_text), parse_fix_plan(pred_text))


def assistant_text_from_messages(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [b.get("text", "") for b in content if b.get("type") == "text"]
            return "\n".join(p for p in parts if p)
    raise ValueError("messages 中无 assistant 标签")


def aggregate_strict_metrics(per_sample: list[dict[str, bool]]) -> dict[str, float]:
    n = max(len(per_sample), 1)
    if not per_sample:
        return {
            "eval_strict_acc": 0.0,
            "eval_parse_rate": 0.0,
            "eval_type_acc": 0.0,
            "eval_line_num_acc": 0.0,
            "eval_line_fix_acc": 0.0,
            "eval_strict_samples": 0.0,
        }

    def rate(key: str) -> float:
        return sum(1 for s in per_sample if s.get(key)) / n

    return {
        "eval_strict_acc": rate("strict_ok"),
        "eval_parse_rate": rate("parse_ok"),
        "eval_type_acc": rate("type_ok"),
        "eval_line_num_acc": rate("line_num_ok"),
        "eval_line_fix_acc": rate("line_fix_ok"),
        "eval_strict_samples": float(len(per_sample)),
    }

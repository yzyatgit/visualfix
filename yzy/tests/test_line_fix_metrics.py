"""line_fix_metrics 单元测试（不依赖 datasets）。"""

from yzy.data.parquet_html_repair import parse_fix_plan
from yzy.training.line_fix_metrics import (
    aggregate_strict_metrics,
    compare_fix_plan_text,
    parsed_plan_valid,
)


def _plan(type_: str, nums: list[int], fixes: list[str]) -> str:
    lines = [f"type: {type_}"] + [f"{n}|{f}" for n, f in zip(nums, fixes)]
    return "\n".join(lines)


def test_strict_ok_full_match():
    gold = _plan("tag", [3, 10], ["<a>", "<b>"])
    assert compare_fix_plan_text(gold, gold)["strict_ok"] is True


def test_strict_fail_wrong_line_num():
    gold = _plan("tag", [3], ["<a>"])
    pred = _plan("tag", [4], ["<a>"])
    r = compare_fix_plan_text(pred, gold)
    assert r["strict_ok"] is False
    assert r["line_num_ok"] is False


def test_strict_fail_missing_line():
    gold = _plan("x", [1, 2], ["a", "b"])
    pred = _plan("x", [1], ["a"])
    assert compare_fix_plan_text(pred, gold)["strict_ok"] is False


def test_parse_fail():
    gold = _plan("x", [1], ["a"])
    r = compare_fix_plan_text("not valid format", gold)
    assert r["parse_ok"] is False
    assert r["strict_ok"] is False


def test_line_fix_strip_normalized():
    gold = _plan("x", [1], ["  hello  "])
    pred = _plan("x", [1], ["hello"])
    assert compare_fix_plan_text(pred, gold)["strict_ok"] is True


def test_aggregate():
    per = [
        {"strict_ok": True, "parse_ok": True, "type_ok": True, "line_num_ok": True, "line_fix_ok": True},
        {"strict_ok": False, "parse_ok": True, "type_ok": True, "line_num_ok": False, "line_fix_ok": False},
    ]
    m = aggregate_strict_metrics(per)
    assert m["eval_strict_acc"] == 0.5
    assert m["eval_strict_samples"] == 2.0


def test_parsed_plan_valid():
    p = parse_fix_plan(_plan("a", [1], ["x"]))
    assert parsed_plan_valid(p) is True
    assert parsed_plan_valid(parse_fix_plan("type:\n")) is False

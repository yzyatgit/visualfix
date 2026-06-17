from yzy.data.parquet_b3_repair import (
    candidates_list,
    compare_repair,
    format_user_prompt_b3,
    parse_repair_xml,
)
from yzy.training.b3_property_constrained_generate import property_vocab_from_candidates


def test_parse_repair_xml():
    xml = """<repair>
  <property>padding</property>
  <old_value>0 120px 0 0</old_value>
  <new_value>0 15px 0 0</new_value>
</repair>"""
    p = parse_repair_xml(xml)
    assert p["parse_ok"]
    assert p["property"] == "padding"
    assert p["old_value"] == "0 120px 0 0"
    assert p["new_value"] == "0 15px 0 0"


def test_compare_strict():
    gold = """<repair>
  <property>margin</property>
  <old_value>0 1px 0 1px</old_value>
  <new_value>0 10px 0 10px</new_value>
</repair>"""
    assert compare_repair(gold, gold)["strict_ok"]


def test_vision_only_prompt_excludes_meta():
    t = format_user_prompt_b3(prompt_mode="vision_only", css_snippet=".a { color: red; }")
    assert "defect_type" not in t
    assert "defect-type" not in t
    assert "candidates" not in t
    assert ".a { color: red; }" in t
    assert "[REPAIR]" in t


def test_images_only_prompt_omits_css():
    t = format_user_prompt_b3(prompt_mode="images_only", css_snippet=".a { color: red; }")
    assert "片段" not in t
    assert ".a { color: red; }" not in t
    assert "[REPAIR]" in t


def test_with_candidates_prompt_lists_properties():
    t = format_user_prompt_b3(
        prompt_mode="with_candidates",
        css_snippet=".x {}",
        candidates='["padding", "margin"]',
    )
    assert "padding" in t
    assert "margin" in t
    assert "候选" in t


def test_candidates_list():
    assert candidates_list('["padding", "margin"]') == ["padding", "margin"]


def test_property_vocab():
    vocab = property_vocab_from_candidates('["padding", "margin"]')
    assert vocab == ["margin", "padding"]

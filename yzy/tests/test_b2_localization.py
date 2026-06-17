from PIL import Image

from yzy.data.parquet_b2_localization import (
    _pad_image_aspect_ratio,
    compare_localization,
    format_user_prompt,
    parse_localization_xml,
    row_to_messages_b2_localization,
    strip_defect_type_from_xml,
)


def test_parse_localization_xml():
    xml = """<localization>
  <target-colour>blue</target-colour>
  <drill>container</drill>
  <defect-type>layout</defect-type>
</localization>"""
    p = parse_localization_xml(xml)
    assert p["parse_ok"]
    assert p["target_colour"] == "blue"
    assert p["drill"] == "container"
    assert p["defect_type"] == "layout"


def test_drill_child_alias():
    xml = """<localization>
  <target-colour>red</target-colour>
  <drill>child</drill>
  <defect-type>style</defect-type>
</localization>"""
    p = parse_localization_xml(xml)
    assert p["drill"] == "child"


def test_compare_strict():
    gold = """<localization>
  <target-colour>none</target-colour>
  <drill>abort</drill>
  <defect-type>none</defect-type>
</localization>"""
    pred = gold
    c = compare_localization(gold, pred)
    assert c["strict_ok"]


def test_vision_only_prompt_no_selector():
    t = format_user_prompt(prompt_mode="vision_only")
    assert "colour-map" not in t
    assert "parent-selector" not in t
    assert "[DIAGNOSE]" in t


def test_pad_extreme_aspect_ratio():
    img = Image.new("RGB", (3200, 10), color=(128, 128, 128))
    out = _pad_image_aspect_ratio(img, max_ratio=199.0)
    w, h = out.size
    assert max(w, h) / min(w, h) <= 199.0


def test_full_prompt_includes_meta():
    t = format_user_prompt(
        prompt_mode="full",
        depth=2,
        parent_selector="#root > div",
        colour_map='{"red": ".a"}',
    )
    assert "colour-map" in t
    assert "#root" in t


def test_vision_only_no_type_prompt():
    t = format_user_prompt(prompt_mode="vision_only_no_type")
    assert "defect-type" not in t
    assert "缺陷类型" not in t
    assert "target-colour" in t
    assert "drill" in t


def test_strip_defect_type_from_xml():
    xml = """<localization>
  <target-colour>blue</target-colour>
  <drill>abort</drill>
  <defect-type>layout</defect-type>
</localization>"""
    out = strip_defect_type_from_xml(xml)
    assert "defect-type" not in out
    assert "blue" in out
    assert "abort" in out


def test_compare_strict_without_defect_type():
    gold = """<localization>
  <target-colour>red</target-colour>
  <drill>child</drill>
  <defect-type>style</defect-type>
</localization>"""
    pred = """<localization>
  <target-colour>red</target-colour>
  <drill>child</drill>
</localization>"""
    c = compare_localization(gold, pred, include_defect_type=False)
    assert c["strict_ok"]
    assert "defect_type_ok" not in c


def test_row_to_messages_strips_defect_type_label():
    from PIL import Image
    import io

    img = Image.new("RGB", (8, 8), color=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png = buf.getvalue()
    gt = """<localization>
  <target-colour>none</target-colour>
  <drill>abort</drill>
  <defect-type>none</defect-type>
</localization>"""
    msgs = row_to_messages_b2_localization(
        image_refer_png=png,
        image_outline_png=png,
        gt_xml=gt,
        prompt_mode="vision_only_no_type",
    )
    assistant = msgs[-1]["content"]
    assert "defect-type" not in assistant

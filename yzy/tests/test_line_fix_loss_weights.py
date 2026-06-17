"""line_fix_loss_weights 单元测试。"""

from yzy.training.line_fix_loss_weights import char_spans_line_fix, token_weights_for_assistant_text


class _Tok:
    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        ids = list(range(len(text)))
        return {
            "input_ids": ids,
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_char_spans_detects_line_num():
    text = "type: tag\n3|<a>\n10|<b>"
    spans = char_spans_line_fix(text)
    cats = {c for _, _, c in spans}
    assert "type" in cats
    assert "line_num" in cats
    assert "line_fix" in cats


def test_token_weights_line_num_higher():
    text = "type: x\n12|hello"
    weights = token_weights_for_assistant_text(
        _Tok(),
        text,
        weights={"type": 1.0, "line_num": 3.0, "line_fix": 1.0, "other": 1.0},
    )
    # '1','2' are line_num chars
    assert weights[text.index("1")] == 3.0
    assert weights[text.index("h")] == 1.0

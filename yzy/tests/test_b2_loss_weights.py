from yzy.training.b2_loss_weights import char_spans_b2_localization, token_weights_for_assistant_text


def test_char_spans_b2_localization():
    text = """<localization>
  <target-colour>blue</target-colour>
  <drill>child</drill>
</localization>"""
    spans = char_spans_b2_localization(text)
    cats = {c for _s, _e, c in spans}
    assert "target_colour" in cats
    assert "drill" in cats


def test_token_weights_boost_fields():
    class _Tok:
        def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
            parts = text.split()
            ids = list(range(len(parts)))
            if return_offsets_mapping:
                off = []
                pos = 0
                for p in parts:
                    off.append((pos, pos + len(p)))
                    pos += len(p) + 1
                return {"input_ids": ids, "offset_mapping": off}
            return {"input_ids": ids}

    text = "<target-colour>blue</target-colour> <drill>child</drill>"
    w = token_weights_for_assistant_text(
        _Tok(),
        text,
        weights={"target_colour": 2.5, "drill": 2.0, "other": 1.0},
    )
    assert max(w) == 2.5

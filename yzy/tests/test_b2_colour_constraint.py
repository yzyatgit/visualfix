from yzy.training.b2_colour_constrained_generate import (
    _target_colour_partial,
    allowed_next_token_ids,
    colour_vocab_from_map,
)


def test_colour_vocab_from_map():
    vocab = colour_vocab_from_map('{"red": ".a", "Blue": "#x"}')
    assert vocab == ["blue", "none", "red"]


def test_colour_vocab_empty():
    assert colour_vocab_from_map(None) == ["none"]
    assert colour_vocab_from_map("") == ["none"]


def test_target_colour_partial_detect():
    assert _target_colour_partial("<localization>\n  <target-colour>bl") == "bl"
    assert _target_colour_partial("<localization><target-colour>blue</target-colour>") is None
    assert _target_colour_partial("<localization><drill>") is None


class _Tok:
    def encode(self, text, add_special_tokens=False):
        # toy: one char one id
        return [ord(text[0])] if text else []


def test_allowed_next_token_ids_prefix():
    tok = _Tok()
    ids = allowed_next_token_ids(tok, "bl", ["blue", "none", "red"])
    assert ids == [ord("u")]


def test_allowed_next_token_ids_complete_allows_close():
    tok = _Tok()
    ids = allowed_next_token_ids(tok, "blue", ["blue", "none"])
    assert ord("<") in ids

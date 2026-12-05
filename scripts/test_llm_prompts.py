"""Small offline check: Base completion and instruction chat are kept separate."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.llm import build_prompt


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "<chat>" + messages[0]["content"] + "</chat>"

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=text)


def main():
    tok = Tokenizer()
    plain = build_prompt(tok, "test", ["good", "bad"], [1, 0], prompt_format="plain")
    assert "<chat>" not in plain and "<think>" not in plain
    assert plain.endswith("Review: test\nSentiment:")
    assert "Review: good\nSentiment: positive" in plain
    assert "Review: bad\nSentiment: negative" in plain
    assert build_prompt(tok, "test").startswith("<chat>")
    try:
        build_prompt(tok, "test", ["good"], [])
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched shots must fail explicitly")
    print("Prompt checks passed")


if __name__ == "__main__":
    main()

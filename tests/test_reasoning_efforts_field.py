# SPDX-License-Identifier: Apache-2.0
"""#152: report the reasoning-effort values the model's own template accepts.

Qwen4 ships no chat template at all -- its checkpoint carries tokenizer code
whose ``apply_chat_template`` declares the accepted values in the parameter's
annotation. Discovery read only template text, so it reported None for a model
the API honours effort on. The declaration is now the source, read as text
with ast and never executed.
"""

import json

from omlx.admin.routes import reasoning_levels
from omlx.model_discovery import detect_reasoning_effort

QWEN4_TOKENIZER = '''
from typing import Literal


class Qwen4Tokenizer:
    def apply_chat_template(
        self,
        conversation,
        tools: list[dict] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: Literal["xhigh", "high", "low", "off"] | None = None,
        preserve_thinking: bool | None = True,
        **kwargs,
    ):
        """Render and tokenize a conversation."""
        return ""
'''


def _write_tokenizer(tmp_path, text, name="tokenization_qwen4.py"):
    (tmp_path / name).write_text(text)
    return tmp_path


class TestTheDeclarationIsTheSource:
    def test_the_values_and_their_declared_order(self, tmp_path):
        _write_tokenizer(tmp_path, QWEN4_TOKENIZER)
        assert detect_reasoning_effort(tmp_path) == ["xhigh", "high", "low", "off"]

    def test_a_union_spelling_is_read(self, tmp_path):
        _write_tokenizer(
            tmp_path,
            '''
from typing import Literal, Optional


def apply_chat_template(messages, reasoning_effort: Optional[Literal["low", "high"]] = None):
    return ""
''',
        )
        assert detect_reasoning_effort(tmp_path) == ["low", "high"]

    def test_the_declaration_wins_over_template_text(self, tmp_path):
        # The code is what the server calls; a template file beside it that
        # names other values is not the renderer.
        _write_tokenizer(tmp_path, QWEN4_TOKENIZER)
        (tmp_path / "chat_template.jinja").write_text(
            "{%- if reasoning_effort in ['medium', 'max'] %}{%- endif %}"
        )
        assert detect_reasoning_effort(tmp_path) == ["xhigh", "high", "low", "off"]

    def test_an_annotation_without_literals_is_not_guessed(self, tmp_path):
        _write_tokenizer(
            tmp_path,
            '''
def apply_chat_template(messages, reasoning_effort: str | None = None):
    return ""
''',
        )
        # No declaration to read and no template: unknown, as before.
        assert detect_reasoning_effort(tmp_path) is None

    def test_a_template_only_checkpoint_is_unchanged(self, tmp_path):
        # Qwen3.6's shape: a template that toggles thinking and never reads
        # effort. None is the right answer for it (#152).
        (tmp_path / "chat_template.jinja").write_text(
            "{%- if enable_thinking %}do not think{%- endif %}"
        )
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({}))
        assert detect_reasoning_effort(tmp_path) is None

    def test_an_unparseable_sibling_does_not_hide_a_declaration(self, tmp_path):
        _write_tokenizer(tmp_path, "def broken(:\n", name="tokenization_broken.py")
        _write_tokenizer(tmp_path, QWEN4_TOKENIZER, name="tokenization_qwen4.py")
        assert detect_reasoning_effort(tmp_path) == ["xhigh", "high", "low", "off"]


class TestOnlyLiteralElementsAreLevels:
    """A string beside the type is not a level, and must not lead the order."""

    def test_annotated_metadata_is_not_a_level(self, tmp_path):
        _write_tokenizer(
            tmp_path,
            '''
from typing import Annotated, Literal


def apply_chat_template(
    messages, reasoning_effort: Annotated[Literal["low", "high"], "docs here"] | None = None
):
    return ""
''',
        )
        assert detect_reasoning_effort(tmp_path) == ["low", "high"]

    def test_a_string_inside_another_call_is_not_a_level(self, tmp_path):
        _write_tokenizer(
            tmp_path,
            '''
from typing import Literal


class SomeEnum(str):
    def __init__(self, value):
        self.value = value


def apply_chat_template(messages, reasoning_effort: Literal["low"] | SomeEnum("x") = None):
    return ""
''',
        )
        assert detect_reasoning_effort(tmp_path) == ["low"]

    def test_a_union_of_literals_keeps_source_order(self, tmp_path):
        _write_tokenizer(
            tmp_path,
            '''
from typing import Literal, Union


def apply_chat_template(
    messages, reasoning_effort: Union[Literal["xhigh", "high"], Literal["low"]] = None
):
    return ""
''',
        )
        assert detect_reasoning_effort(tmp_path) == ["xhigh", "high", "low"]


class TestTheFileIsNeverExecuted:
    def test_a_side_effect_at_import_does_not_run(self, tmp_path):
        marker = tmp_path / "executed"
        _write_tokenizer(
            tmp_path,
            f'''
open({str(marker)!r}, "w").write("ran")
raise SystemExit("a model repo must not run at discovery")


def apply_chat_template(messages, reasoning_effort: Literal["high"] = None):
    return ""
''',
        )
        assert detect_reasoning_effort(tmp_path) == ["high"]
        assert not marker.exists()


class TestTheSliderOrdersWhatTheModelDeclares:
    def test_qwen4_keeps_its_stops_in_slider_order(self):
        # The field is the model's declared order; the slider is "off" first,
        # then ascending. This is what the chat UI showed before #152, so the
        # fix does not move the control while it fills the field.
        levels = reasoning_levels(
            {
                "config_model_type": "qwen4_moe",
                "reasoning_efforts": ["xhigh", "high", "low", "off"],
                "thinking_default": None,
            }
        )
        assert levels == ["off", "low", "high", "xhigh"]

    def test_an_unknown_value_keeps_its_declared_place_at_the_end(self):
        levels = reasoning_levels(
            {
                "config_model_type": "some_new_family",
                "reasoning_efforts": ["ultra", "max", "low"],
                "thinking_default": None,
            }
        )
        assert levels == ["low", "max", "ultra"]

    def test_the_field_itself_is_not_narrowed_to_the_slider(self, tmp_path):
        _write_tokenizer(tmp_path, QWEN4_TOKENIZER)
        assert "off" in detect_reasoning_effort(tmp_path)

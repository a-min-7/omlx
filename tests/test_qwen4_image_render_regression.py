# SPDX-License-Identifier: Apache-2.0
"""Regression check for upstream #6737: render a Qwen4 image message.

#6737 reports an HTTP 500 for Qwen4 VLM image requests on 0.8.7 with a
TypeError ("can only concatenate str (not list) to str") raised through the
Qwen4 chat shim. The rebased tree's render path is byte-identical to the old
fork 47fd0c6c for Qwen4 (the inline renderer moved verbatim into
``_render_vlm_prompt`` and the media-token escape is a no-op for qwen4_moe).

This test drives ``VLMBatchedEngine._render_vlm_prompt`` with a Qwen4-style
Python segment tokenizer (the real Qwen4Tokenizer renders content parts in
Python, including ``type: "image"`` parts) installed through
``install_segment_chat``, and renders a text + image_url message. It pins
that the image placeholder and text reach the prompt and token ids.
"""

from __future__ import annotations

from types import SimpleNamespace

from omlx.engine.vlm import VLMBatchedEngine
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches.ernie5_5.processing import TokenizedPrompt
from omlx.patches.mlx_vlm_qwen4_exp_compat.chat import install_segment_chat

IMAGE_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"


class _Qwen4StyleTokenizer:
    """The Python encoder contract of Qwen4Tokenizer.apply_chat_template."""

    def __init__(self):
        self.seen = []

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=False,
        tokenize=False,
        **kwargs,
    ):
        self.seen.append((conversation, tokenize, add_generation_prompt))
        rendered_parts = []
        for message in conversation:
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    part_type = part.get("type")
                    if part_type == "text":
                        rendered_parts.append(part.get("text", ""))
                    elif part_type in ("image", "image_url"):
                        rendered_parts.append(IMAGE_BLOCK)
                    else:
                        raise ValueError(
                            f"unsupported content part type: {part_type!r}"
                        )
            else:
                rendered_parts.append(str(content))
        prompt = "<|im_start|>user\n" + "".join(rendered_parts) + "<|im_end|>\n"
        if add_generation_prompt:
            prompt += "<|im_start|>assistant\n"
        if tokenize:
            return [7, *[10 + (ord(ch) % 50) for ch in prompt], 8]
        return prompt


def test_qwen4_image_message_renders_through_the_python_chat_shim():
    assert compat.apply_mlx_vlm_qwen4_exp_compat_patch() in {True, False}
    tokenizer = _Qwen4StyleTokenizer()
    processor = SimpleNamespace(tokenizer=tokenizer)
    install_segment_chat(processor)

    engine = VLMBatchedEngine(model_name="qwen4-render-test")
    engine._vlm_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe"))
    engine._processor = processor
    engine._tokenizer = tokenizer
    engine._enable_thinking = None

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Name the colors in the quadrants."},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        }
    ]

    prompt, ranges, formatted, target = engine._render_vlm_prompt(
        messages,
        model_type="qwen4_moe",
        num_images=1,
        num_audios=0,
        num_videos=0,
        chat_template_kwargs=None,
        tools=None,
        is_partial=False,
    )

    assert target is processor
    assert ranges == [(0, 1)]
    assert isinstance(prompt, TokenizedPrompt)
    text = str(prompt)
    assert IMAGE_BLOCK in text
    assert "Name the colors in the quadrants." in text
    assert len(prompt.token_ids) > 2
    # The shim called the Python renderer with tokenize=True, then tokenize=False.
    assert [call[1] for call in tokenizer.seen] == [True, False]
    # Formatted message carries the image part that the Python renderer
    # turns into the image placeholder block.
    assert any(
        isinstance(part, dict) and part.get("type") == "image"
        for part in formatted[0]["content"]
    )

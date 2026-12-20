# SPDX-License-Identifier: Apache-2.0
"""Collision comparison: fork #152 tokenizer discovery vs upstream Qwen4 list.

The rebase conflict in routes.reasoning_levels() was:

* upstream 0.8.7 hardcodes ``qwen4_moe -> ["off", "low", "high", "xhigh"]``
  (and added the same hardcoded shape for ``mistral_large5``), while
* fork #152 removes the Qwen4 hardcoded branch and reads the levels from the
  model's own ``apply_chat_template`` declaration (``reasoning_efforts``).

Current resolution keeps upstream's ``mistral_large5`` branch and removes
only the Qwen4 branch.  The comparison below runs the same model-info entries
through both resolutions: current discovery (route code) vs upstream 0.8.7's
hardcoded Qwen4 branch.  It reports the exact slider stops each gives.
"""

from __future__ import annotations

from omlx.admin import routes


def _upstream_v087_resolution(model_info: dict) -> list[str]:
    """What upstream 0.8.7 returns: its hardcoded Qwen4 branch wins first."""
    model_type = (
        (model_info.get("config_model_type") or "").lower().replace("-", "_")
    )
    if model_type == "qwen4_moe":
        return ["off", "low", "high", "xhigh"]
    # Every other family (including upstream's mistral_large5 branch) is
    # identical to the current route body.
    return routes.reasoning_levels(model_info)


CASES = [
    (
        "qwen4 declared full order",
        {
            "config_model_type": "qwen4_moe",
            "reasoning_efforts": ["xhigh", "high", "low", "off"],
        },
        ["off", "low", "high", "xhigh"],
        ["off", "low", "high", "xhigh"],
    ),
    (
        "qwen4 declared subset (no xhigh)",
        {
            "config_model_type": "qwen4_moe",
            "reasoning_efforts": ["low", "off", "high"],
        },
        ["off", "low", "high"],
        ["off", "low", "high", "xhigh"],
    ),
    (
        "qwen4 without discovery metadata",
        {"config_model_type": "qwen4_moe"},
        [],
        ["off", "low", "high", "xhigh"],
    ),
    (
        "qwen4 declared unknown extra level",
        {
            "config_model_type": "qwen4_moe",
            "reasoning_efforts": ["xhigh", "high", "low", "off", "minimal"],
        },
        ["off", "low", "high", "xhigh", "minimal"],
        ["off", "low", "high", "xhigh"],
    ),
    (
        "mistral_large5 (upstream branch kept by both)",
        {"config_model_type": "mistral_large5"},
        ["low", "high", "max"],
        ["low", "high", "max"],
    ),
]


def test_qwen4_reasoning_levels_collision():
    observed = {}
    for name, info, expected_current, expected_upstream in CASES:
        current = routes.reasoning_levels(info)
        upstream = _upstream_v087_resolution(info)
        observed[name] = {"current": current, "upstream": upstream}
        assert current == expected_current, name
        assert upstream == expected_upstream, name

    # Differences exist only when the model's declaration disagrees with the
    # old hardcoded list or is absent: 4 of 5 scenarios differ on Qwen4 or
    # agree; the header case and mistral case agree.
    assert observed["qwen4 declared subset (no xhigh)"]["current"] != observed[
        "qwen4 declared subset (no xhigh)"
    ]["upstream"]
    assert observed["qwen4 without discovery metadata"]["current"] == []
    assert observed["qwen4 without discovery metadata"]["upstream"] == [
        "off",
        "low",
        "high",
        "xhigh",
    ]

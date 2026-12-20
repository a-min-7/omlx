# SPDX-License-Identifier: Apache-2.0
"""Collision comparison: fork #139 VLM suffix split vs local VLM prefill.

Upstream 0.8.7 keeps the old behaviour for a VLM request with a helper: the
helper is not used when the request carries media embeds, so the host prefills
all tokens.  Fork #139 (rebased cleanly over upstream's scheduler changes)
adds a capability-gated split: when the helper's data hello advertises
``vlm_suffix``, the host prefills the media span, hands the text suffix to the
helper with the span KV as base, and sends the model's mRoPE delta in the
helper feed.

Two resolutions of the collision:

A. current head: keep fork #139, inert until the helper advertises the flag.
B. upstream-only: no suffix split; host prefills the whole prompt locally.

Both are run on the same 2,104-token prompt (2 image rows + 2,100 suffix
tokens) and the same model delta=12, measuring the token split and the arrays
that reach the helper's first chunk.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from omlx.prefill_helper.adapters import adapter_for
from omlx.prefill_helper.session import MIN_TOKENS, PrefillHelperSession
from omlx.scheduler import Scheduler

IMAGE_TOKEN = 99
TOKENS = [1, 2, IMAGE_TOKEN, IMAGE_TOKEN] + list(range(100, 100 + 2100))
MODEL = SimpleNamespace(
    config=SimpleNamespace(image_token_id=IMAGE_TOKEN),
    _language_model=SimpleNamespace(_rope_deltas=mx.array([[12]])),
)


def _helper(*, advertises_suffix: bool):
    info = {"vlm_suffix": True} if advertises_suffix else {}
    return SimpleNamespace(
        client=SimpleNamespace(info=info),
        accepts=lambda n: n >= MIN_TOKENS,
    )


def _plan(helper) -> dict:
    cut = Scheduler._vlm_suffix_start(MODEL, TOKENS)
    takes = Scheduler._helper_takes_vlm_suffix(helper)
    rest = TOKENS[cut:]
    if takes and cut and len(rest) - 1 >= MIN_TOKENS and helper.accepts(len(rest) - 1):
        return {
            "path": "helper-suffix",
            "host_span_tokens": cut + 1,  # tokens[: cut + 1] prefilled here
            "helper_suffix_tokens": len(rest) - 1,  # helper prefills rest[:-1]
            "delta_feed": Scheduler._vlm_suffix_delta(MODEL),
        }
    return {
        "path": "local",
        "host_span_tokens": len(TOKENS) - 1,  # host prefills tokens[:-1]
        "helper_suffix_tokens": 0,
        "delta_feed": 0,
    }


def _first_helper_chunk_keys(extra_feed):
    class _Client:
        info: dict = {}

        def submit(self, tokens, grid, prefix, *, layers=None, feed=None, capture=None):
            self.captured = feed
            return SimpleNamespace(chunks=list(grid))

    client = _Client()
    session = PrefillHelperSession(
        client, None, None, 1, "helper", [1.0], fixed_layers=1
    )
    session.adapter = SimpleNamespace(
        job_feed=lambda *args: (
            lambda index: {"rope": (np.zeros(2, np.float32), "float32")}
        ),
        prefix_state=lambda *args: None,
    )
    session.start(
        "r",
        np.arange(8, dtype=np.int32),
        [8],
        None,
        extra_feed=extra_feed,
    )
    arrays = client.captured(0)
    delta = int(arrays["delta"][0]) if "delta" in arrays else 0
    return sorted(arrays), delta


def test_vlm_suffix_split_collision_between_139_and_local_prefill():
    declared = _helper(advertises_suffix=True)
    silent = _helper(advertises_suffix=False)

    current_plan = _plan(declared)
    local_plan = _plan(silent)

    assert current_plan == {
        "path": "helper-suffix",
        "host_span_tokens": 5,
        "helper_suffix_tokens": 2099,
        "delta_feed": 12,
    }
    assert local_plan == {
        "path": "local",
        "host_span_tokens": 2103,
        "helper_suffix_tokens": 0,
        "delta_feed": 0,
    }

    # The arrays reaching the helper's first chunk carry the delta only on
    # the split path: both adapters advertise the capability, old helpers do
    # not (upstream-only path has no extra_feed).
    assert adapter_for("qwen3_5_moe").supports_vlm_suffix is True
    assert adapter_for("qwen4_moe").supports_vlm_suffix is True
    split_keys, split_delta = _first_helper_chunk_keys(
        {"delta": (np.int32(current_plan["delta_feed"]), "int32")}
    )
    local_keys, local_delta = _first_helper_chunk_keys(None)
    assert (split_keys, split_delta) == (["delta", "rope"], 12)
    assert (local_keys, local_delta) == (["rope"], 0)

# SPDX-License-Identifier: Apache-2.0
"""Collision comparison: Qwen4 helper adapter — fork #139/#205 vs upstream #6015.

The rebased ``omlx/prefill_helper/adapters/qwen4_exp.py`` carries both sides:

* upstream 0.8.7 (#6015) dequantizes affine4/affine8 QSA KV tuples in
  ``_cache_state`` so the helper can return a quantized cache's keys/values;
* fork #139 adds the mRoPE position delta for a VLM text suffix and the
  ``supports_vlm_suffix`` capability; fork #205 makes the helper's contracts
  name the model's own family (a helper advertising only qwen4_exp is refused
  for qwen4_moe).

The same Qwen4 scenario is run under current combined resolution and under
the upstream-only resolution (no fork delta/capability/family check), with
the quantized KV state measured too.  Both options are reported as behaviour
and numbers rather than silently choosing one.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx

from omlx.prefill_helper import agent, wire
from omlx.prefill_helper.adapters import adapter_for
from omlx.prefill_helper.adapters.qwen4_exp import _cache_state, _positions


def _quantized_qsa_item():
    # [1, 1, tokens=8, head_dim=128] at affine 8-bit; _cache_state accepts the
    # (weights, scales, biases) tuple the quantized QSA cache holds.
    data = mx.full((1, 1, 8, 128), 3.0, dtype=mx.float32)
    quantized = tuple(mx.quantize(data, group_size=64, bits=8))
    return SimpleNamespace(
        offset=8,
        keys=quantized,
        values=quantized,
        group_size=64,
        bits=8,
        index_keys=mx.ones((1, 8, 4), dtype=mx.float16),
        index_position_ids=mx.arange(8, dtype=mx.int32)[None],
        update_indexer=lambda: None,
    )


def _old_permissive_family_check(info: dict, adapter, name: str):
    """Fork #205's pre-change rule: any of adapter.model_types may match."""
    contracts = info.get("contracts") or {}
    theirs = next(
        (contracts[t] for t in adapter.model_types if t in contracts), None
    )
    if theirs is None:
        return f"{name} does not support this model family yet."
    if theirs != adapter.contract:
        return f"{name} and this Mac disagree on this model family."
    return None


def test_qwen4_helper_adapter_collision_between_139_205_and_6015():
    qwen4_moe = adapter_for("qwen4_moe")
    qwen4_exp = adapter_for("qwen4_exp")
    assert qwen4_moe is not None and qwen4_exp is not None
    assert qwen4_moe is not qwen4_exp  # per-family instances (#205)

    # --- fork #139 delta + capability ----- --------------------------------
    item = SimpleNamespace(offset=100)
    current_positions = _positions(item, 3, 7)[0].tolist()
    upstream_only_positions = _positions(item, 3, 0)[0].tolist()
    assert current_positions == [107, 108, 109]
    assert upstream_only_positions == [100, 101, 102]
    assert qwen4_moe.supports_vlm_suffix is True
    assert getattr(SimpleNamespace(), "supports_vlm_suffix", False) is False

    # --- upstream #6015 quantized KV dequant is preserved -----------------
    state = _cache_state(0, _quantized_qsa_item(), 0)
    assert state["0.k"].shape == (1, 1, 8, 128)
    assert state["0.v"].shape == (1, 1, 8, 128)
    assert abs(float(state["0.k"].mean().item()) - 3.0) < 1e-3
    assert float(state["0.k"].mean().item()) == float(state["0.v"].mean().item())

    # --- fork #205 family contract vs old permissive check ----------------
    exp_only_helper = {
        "data_protocol": wire.PROTOCOL,
        "contracts": {"qwen4_exp": 1},
    }
    current = agent.incompatible(exp_only_helper, qwen4_moe, "helper")
    old = _old_permissive_family_check(exp_only_helper, qwen4_moe, "helper")
    assert current == "helper does not support this model family yet."
    assert old is None
    # The qwen4_exp model itself still matches the same helper.
    assert agent.incompatible(exp_only_helper, qwen4_exp, "helper") is None

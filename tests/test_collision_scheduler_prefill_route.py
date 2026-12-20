# SPDX-License-Identifier: Apache-2.0
"""Collision comparison: scheduler prefill loops — Qwen4 gathered route.

The rebased scheduler overlaps upstream 0.8.7 and fork patches in
``_do_external_prefill``, ``_run_prefill_chunks`` and ``_schedule_waiting``.
The one behaviour-changing overlap is upstream #6565: ``_qwen4_text_gathered_pricing``
dropped its ``position_ids`` argument and now sends image-region prefill
chunks through gathered QSA (the runtime no longer prices them dense). Fork
#132 / the width ladder / long-prefill breakdown call the same route with
only (query_tokens, cache_tokens), so they inherit the new upstream answer.

Same scenario under both resolutions:

* pre-rebase route: a concrete image chunk with differing 3-D mRoPE planes
  fails the broadcast test -> dense (False);
* rebased upstream #6565 route: no position-plane test -> gathered (True)
  when the shared query/cache budget allows.

Text chunks (identical planes) and an over-budget chunk are controls.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx

from omlx.scheduler import Scheduler


def _scheduler(*, budget_allows: bool):
    monitor = SimpleNamespace(
        qwen4_gathered_prefill_route=lambda query, cache: budget_allows
    )
    return SimpleNamespace(memory_monitor=monitor)


def _old_routed_gathered(scheduler, position_ids, length: int) -> bool:
    """Pre-rebase resolution: budget route AND the mRoPE plane broadcast test."""
    if not scheduler.memory_monitor.qwen4_gathered_prefill_route(length, 0):
        return False
    if position_ids.ndim == 2:
        return tuple(position_ids.shape) == (1, length)
    if position_ids.ndim != 3 or tuple(position_ids.shape) != (3, 1, length):
        return False
    return bool(
        mx.array_equal(position_ids[0], position_ids[1]).item()
        and mx.array_equal(position_ids[1], position_ids[2]).item()
    )


def _current_routed_gathered(scheduler, length: int) -> bool:
    return Scheduler._qwen4_text_gathered_pricing(
        scheduler, query_tokens=length, cache_tokens=0
    )


def test_qwen4_scheduler_prefill_route_collision():
    length = 8
    # A real image-region mRoPE: the three planes hold different positions.
    image_ids = mx.stack(
        [
            mx.arange(length, dtype=mx.int32),
            mx.arange(length, dtype=mx.int32) + 10,
            mx.arange(length, dtype=mx.int32) + 20,
        ]
    )[None, :, :]  # [1, 3, L] -> mRoPE [3, 1, L] after plane swap below
    image_positions = mx.transpose(image_ids, (1, 0, 2))
    assert image_positions.shape == (3, 1, length)
    # Text-only: all three planes carry the same broadcast positions.
    text_positions = mx.broadcast_to(
        mx.arange(length, dtype=mx.int32)[None, None, :], (3, 1, length)
    )

    allowed = _scheduler(budget_allows=True)
    blocked = _scheduler(budget_allows=False)

    # Same image chunk: old route is dense, current upstream route is gathered.
    current_image = _current_routed_gathered(allowed, length)
    old_image = _old_routed_gathered(allowed, image_positions, length)
    assert current_image is True
    assert old_image is False

    # Text chunk agrees (gathered in both).
    assert _current_routed_gathered(allowed, length) is True
    assert _old_routed_gathered(allowed, text_positions, length) is True

    # Over-budget chunk is dense in both.
    assert _current_routed_gathered(blocked, length) is False
    assert _old_routed_gathered(blocked, image_positions, length) is False

# SPDX-License-Identifier: Apache-2.0
"""Collision comparison: fork #202 keep_cache vs upstream abort-phase test (#6737 era).

The rebase conflict in ``EngineCore.abort_all_requests`` was between:

* upstream 0.8.7 adding ``request = requests.get(rid)`` and the phase wording
  ("Request aborted mid-prefill: ..." / "during generation: ..."), and
* fork #202 passing ``keep_cache`` to ``scheduler.abort_request`` so the
  restart drain stores a prompt-boundary snapshot.

Two resolutions are possible for the ``abort_request`` call:

A. always pass the keyword (``abort_request(rid, keep_cache=keep_cache)``) —
   the fork's original line. It is correct for the real Scheduler, but the
   upstream test double ``abort_and_drain(rid)`` (tests/test_engine_core.py)
   only accepts one argument, so ``test_abort_all_requests_names_the_phase``
   raises TypeError.
B. pass the keyword only when True (current rebased head) — the one-argument
   double (and any legacy scheduler double) keeps working, while the drain
   still requests the snapshot. The real Scheduler defaults keep_cache=False,
   so memory-pressure aborts are byte-identical.

This file runs the same two scenarios against both resolutions and pins the
numbers/behaviour each gives.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from omlx.engine_core import EngineCore
from omlx.output_collector import RequestOutputCollector


def _engine(abort_request):
    engine = EngineCore.__new__(EngineCore)
    engine._output_collectors = {
        "prefill": RequestOutputCollector(aggregate=False),
        "decode": RequestOutputCollector(aggregate=False),
    }
    engine._finished_at = {}
    engine._finished_events = {}
    engine._wake_engine_loop = lambda: None
    engine.scheduler = SimpleNamespace(
        requests={
            "prefill": SimpleNamespace(
                num_output_tokens=0, is_finished=lambda: False
            ),
            "decode": SimpleNamespace(num_output_tokens=5, is_finished=lambda: False),
        },
        _pending_abort_ids=set(),
        _memory_hard_limit_bytes=10 << 30,
        _memory_hard_watermark_bytes=8 << 30,
        _memory_static_ceiling_bytes=0,
        _memory_dynamic_ceiling_bytes=0,
        _memory_metal_cap_bytes=0,
        _memory_guard_tier="balanced",
        abort_request=abort_request,
    )
    return engine


class _LegacyDouble:
    """The upstream test's one-argument abort_request(rid) double."""

    def __init__(self):
        self.calls = []

    def __call__(self, rid):
        self.calls.append((rid, None))


class _KeywordDouble:
    """The real Scheduler signature: abort_request(rid, keep_cache=False)."""

    def __init__(self):
        self.calls = []

    def __call__(self, rid, keep_cache=False):
        self.calls.append((rid, keep_cache))


def _always_keyword_resolution(engine, rid, keep_cache=False):
    """Resolution A's call (what the fork's original line did)."""
    engine.scheduler.abort_request(rid, keep_cache=keep_cache)


@pytest.mark.asyncio
async def test_one_argument_double_accepts_only_resolution_b():
    legacy = _LegacyDouble()
    engine = _engine(legacy)

    # Resolution A: always keyword -> TypeError on the upstream double.
    with pytest.raises(TypeError, match="unexpected keyword argument 'keep_cache'"):
        _always_keyword_resolution(engine, "prefill")

    # Resolution B (current head): memory-pressure abort calls it with one arg.
    with patch("omlx.utils.proc_memory.get_phys_footprint", return_value=10 << 30):
        count = await EngineCore.abort_all_requests(engine)
    assert count == 2
    assert legacy.calls == [("prefill", None), ("decode", None)]


@pytest.mark.asyncio
async def test_real_scheduler_signature_gets_phase_message_and_keep_cache():
    scheduler = _KeywordDouble()
    engine = _engine(scheduler)
    with patch("omlx.utils.proc_memory.get_phys_footprint", return_value=10 << 30):
        count = await EngineCore.abort_all_requests(engine)
    assert count == 2
    # Memory-pressure abort: keep_cache stays False (scheduler default).
    assert scheduler.calls == [("prefill", False), ("decode", False)]
    prefill = engine._output_collectors["prefill"].get_nowait()
    decode = engine._output_collectors["decode"].get_nowait()
    assert prefill.error.startswith(
        "Request aborted mid-prefill: process memory limit exceeded"
    )
    assert decode.error.startswith(
        "Request aborted during generation: process memory limit exceeded"
    )

    # Restart drain (#202): keep_cache=True reaches the snapshot store.
    scheduler.calls.clear()
    engine = _engine(scheduler)
    count = await EngineCore.abort_all_requests(
        engine, reason="oMLX is restarting", error_code="server_draining",
        keep_cache=True,
    )
    assert count == 2
    assert scheduler.calls == [("prefill", True), ("decode", True)]
    prefill = engine._output_collectors["prefill"].get_nowait()
    assert prefill.error == "oMLX is restarting"

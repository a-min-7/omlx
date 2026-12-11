# SPDX-License-Identifier: Apache-2.0
"""Long-context Stage A instrumentation (longcontext-admission-plan-2026-12-11).

A prompt above 32k logs one non-overlapping memory breakdown at admission and,
at chunk boundaries, on a 32k context grid plus edge-triggered guard events
(decision-class change, final chunk) — a 905k request reads as ~29 rows, not
thousands. The partition is a derivation, not a sum of the raw fields:
``mx_active``, ``phys_footprint`` and the pool overlap, so the buckets must
close exactly to the guard's peak with a named residual.

The chunk tests drive the emission loop the chunk runner calls; only the
memory probes and the transient bound are patched, the same way the
chunk-throttle tests do.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _PrefillChunkPlan,
    _PrefillState,
)

GIB = 1024**3


def _scheduler() -> Scheduler:
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=4096,
        chunked_prefill=True,
        paged_cache_block_size=0,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    scheduler.memory_monitor = SimpleNamespace(
        _baseline_memory=int(21 * GIB),
        # 128 KiB per token, the shape of a small dense KV estimate.
        estimate_resident_kv_bytes=lambda tokens, chunk_tokens=1: (
            int(tokens) * 128 * 1024
        ),
    )
    scheduler._memory_guard_tier = "balanced"
    scheduler._memory_ceiling_bytes = int(84 * GIB)
    scheduler._memory_hard_limit_bytes = int(80 * GIB)
    scheduler._memory_hot_cache_reserved_bytes = int(3.65 * GIB)
    scheduler._memory_dynamic_ceiling_terms = {
        "omlx": int(60 * GIB),
        "free": int(20 * GIB),
        "inactive": int(4 * GIB),
        "other_apps": 0,
        "reserve": int(2 * GIB),
        "released": int(1 * GIB),
        "dynamic": int(84 * GIB),
    }
    scheduler._prefill_headroom_safety = 0.95
    return scheduler


def _long_request(prompt_tokens: int = 40_000) -> SimpleNamespace:
    return SimpleNamespace(
        request_id="req-long",
        num_prompt_tokens=prompt_tokens,
        cached_tokens=0,
        _long_prefill_kv_exact=int(10 * GIB),
    )


def _state(request, *, processed: int, remaining: int) -> _PrefillState:
    return _PrefillState(
        request=request,
        cache=[],
        tokens_remaining=SimpleNamespace(shape=(1, remaining)),
        last_token=[1],
        tokens_processed=processed,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=request.num_prompt_tokens,
    )


def _patch_probes(monkeypatch):
    monkeypatch.setattr(
        Scheduler,
        "_admission_transient_bound",
        lambda self, n, kv_len, gathered_core=False: int(0.75 * GIB),
    )
    monkeypatch.setattr(Scheduler, "_hot_cache_cpu_bytes", lambda self: int(3 * GIB))
    monkeypatch.setattr("omlx.scheduler.mx.get_active_memory", lambda: int(40 * GIB))
    monkeypatch.setattr("omlx.scheduler.mx.get_cache_memory", lambda: int(2 * GIB))
    monkeypatch.setattr("omlx.scheduler.get_phys_footprint", lambda: int(60 * GIB))
    monkeypatch.setattr(
        "omlx.scheduler.unreleased_graphics_bytes", lambda mlx_bytes: int(1 * GIB)
    )


def _plan(state, tokens: int = 4096, *, throttled: bool = False):
    return _PrefillChunkPlan(
        state=state,
        tokens=tokens,
        requested_step=4096,
        gathered_core=False,
        qwen4_accounting=False,
        throttled=throttled,
        started=0.0,
    )


def _emitted(caplog):
    return [
        record
        for record in caplog.records
        if record.name == "omlx.scheduler"
        and record.getMessage().startswith("long_prefill[chunk]")
    ]


def test_partition_closes_exactly_with_a_named_residual():
    """Every byte of the peak lands in exactly one bucket, KV separate from pool."""
    current = int(62.03 * GIB)
    weights = int(21.0 * GIB)
    request_kv = int(6.0 * GIB)
    pool = int(2.5 * GIB)
    transient = int(0.75 * GIB)
    reserved = int(3.65 * GIB)
    peak = current + transient + reserved

    footprint = Scheduler._prefill_partition(
        current=current,
        weights=weights,
        request_kv=request_kv,
        pool=pool,
        predicted_transient=transient,
        reserved=reserved,
        footprint_branch=True,
    )
    assert sum(footprint.values()) == peak
    assert footprint["weights"] == weights
    assert footprint["request_kv"] == request_kv
    assert footprint["reusable_pool"] == pool
    assert footprint["other_transients"] == transient
    assert footprint["reservation_deduction"] == reserved
    # The KV bucket moves KV growth out of the residual, which is the whole
    # point of the stage; it is not the admission prediction (kv_exact).
    assert footprint["unaccounted"] == current - weights - request_kv - pool
    assert footprint["unaccounted"] >= 0

    # On the active branch the pool is not inside current, so charging it
    # would double-count: the bucket drops to zero and the sum still closes.
    active = Scheduler._prefill_partition(
        current=current,
        weights=weights,
        request_kv=request_kv,
        pool=pool,
        predicted_transient=transient,
        reserved=reserved,
        footprint_branch=False,
    )
    assert active["reusable_pool"] == 0
    assert active["unaccounted"] == current - weights - request_kv
    assert sum(active.values()) == peak

    # A KV estimate larger than the unclaimed current is capped, never
    # negative, and a baseline larger than current is capped the same way.
    clamped = Scheduler._prefill_partition(
        current=int(1 * GIB),
        weights=int(5 * GIB),
        request_kv=int(4 * GIB),
        pool=int(3 * GIB),
        predicted_transient=0,
        reserved=0,
        footprint_branch=True,
    )
    assert clamped["weights"] == int(1 * GIB)
    assert clamped["request_kv"] == 0
    assert clamped["reusable_pool"] == 0
    assert clamped["unaccounted"] == 0
    assert sum(clamped.values()) == int(1 * GIB)


def test_the_context_grid_limits_chunk_rows(monkeypatch, caplog):
    """One row per 32k of context, not one per chunk."""
    scheduler = _scheduler()
    request = _long_request()
    first = _plan(_state(request, processed=10_000, remaining=29_000))
    same_grid = _plan(_state(request, processed=14_096, remaining=24_904))
    next_grid = _plan(_state(request, processed=30_000, remaining=10_000))
    _patch_probes(monkeypatch)

    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        scheduler._log_prefill_chunk_breakdowns([first])
        assert len(_emitted(caplog)) == 1

        scheduler._log_prefill_chunk_breakdowns([same_grid])
        assert len(_emitted(caplog)) == 1, "same 32k bucket must not log"

        scheduler._log_prefill_chunk_breakdowns([next_grid])
        assert len(_emitted(caplog)) == 2, "the next bucket must log"

    line = _emitted(caplog)[0].getMessage()
    assert "partition={weights=" in line
    assert "request_kv=" in line
    assert "reusable_pool=" in line
    assert "unaccounted=" in line
    assert "branch=" in line
    assert "dynamic_terms=" in line
    assert "prompt_tokens=40000" in line
    assert "chunk_tokens=4096" in line
    assert "kv_len=10000" in line
    # The KV bucket is the live resident estimate through this chunk
    # (base 0 + processed 10000 + chunk 4096), not the admission kv_exact.
    assert "kv_context_tokens=14096" in line
    assert "request_kv_est_gib=1.72" in line


def test_a_decision_class_change_forces_a_row(monkeypatch, caplog):
    """A shrink is a state: only entering/leaving it logs, not every chunk."""
    scheduler = _scheduler()
    request = _long_request()
    fit = _plan(_state(request, processed=10_000, remaining=29_000))
    shrink = _plan(_state(request, processed=10_400, remaining=28_600), throttled=True)
    shrink_again = _plan(
        _state(request, processed=10_800, remaining=28_200), throttled=True
    )
    _patch_probes(monkeypatch)

    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        scheduler._log_prefill_chunk_breakdowns([fit])
        assert len(_emitted(caplog)) == 1

        scheduler._log_prefill_chunk_breakdowns([shrink])
        assert len(_emitted(caplog)) == 2, "fit -> shrink must log"

        scheduler._log_prefill_chunk_breakdowns([shrink_again])
        assert len(_emitted(caplog)) == 2, "a continuing shrink must not log"


def test_the_final_chunk_forces_a_row(monkeypatch, caplog):
    """The last chunk logs even when its bucket and class are unchanged."""
    scheduler = _scheduler()
    request = _long_request()
    first = _plan(_state(request, processed=10_000, remaining=29_000))
    end = _plan(_state(request, processed=12_000, remaining=4_096), tokens=4_096)
    _patch_probes(monkeypatch)

    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        scheduler._log_prefill_chunk_breakdowns([first])
        assert len(_emitted(caplog)) == 1

        scheduler._log_prefill_chunk_breakdowns([end])
        assert len(_emitted(caplog)) == 2


def test_short_prompts_do_not_log(monkeypatch, caplog):
    """Below the threshold the run-site emission loop stays silent."""
    scheduler = _scheduler()
    request = _long_request(prompt_tokens=1_024)
    plan = _plan(_state(request, processed=500, remaining=524), tokens=512)
    _patch_probes(monkeypatch)

    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        scheduler._log_prefill_chunk_breakdowns([plan])

    assert not [
        record
        for record in caplog.records
        if record.name == "omlx.scheduler" and "long_prefill[" in record.getMessage()
    ]


@pytest.mark.parametrize("phase", ["admission", "chunk"])
def test_the_line_never_raises(monkeypatch, caplog, phase):
    """A broken probe is swallowed at debug level, never a prefill failure."""
    scheduler = _scheduler()
    request = _long_request()

    def explode(*args, **kwargs):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(Scheduler, "_prefill_usage_snapshot", explode)
    with caplog.at_level(logging.DEBUG, logger="omlx.scheduler"):
        scheduler._log_long_prefill_breakdown(
            phase=phase,
            request=request,
            kv_len=10_000,
            chunk_tokens=4096,
            predicted_transient=1,
            kv_exact=int(10 * GIB),
        )
    assert [
        record
        for record in caplog.records
        if "long-prefill breakdown failed" in record.getMessage()
    ]

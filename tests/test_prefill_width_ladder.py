# SPDX-License-Identifier: Apache-2.0
"""M2 helper-chunk width ladder (longcontext-admission-plan-2026-12-11).

The ladder narrows a helper chunk from today's fixed step to 3072 or 2048
when its projected peak would not fit ``target - margin``. The plan is made
once, priced at admission, carried by the submit path, and the per-chunk
gate keeps its own evaluation through the same transient bound. The setting
defaults off; with it off the grid is byte-identical to today's.

The transient model is the plan's measured linear form,
``T(ctx, w) ≈ ctx_k x (0.00383 + 4.45e-6 x w) GiB`` (plan §2), with the
safety multiplier folded out of the monitor's static estimate so the bound
the scheduler prices is exactly ``T``.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _PrefillState,
)

GIB = 1024**3


class _LadderMonitor:
    """Deterministic monitor: the plan's measured transient curve."""

    _baseline_memory = int(20 * GIB)

    def estimate_chunk_transient_bytes(self, n_tokens, kv_len, *, gathered_core=False):
        per_token_gib = (0.00383 + 4.45e-6 * int(n_tokens)) / 1000.0
        # _predicted_chunk_transient multiplies the static term by the
        # safety factor; fold it out so the bound equals the plan's T.
        return int(
            int(kv_len) * per_token_gib * GIB / Scheduler._PREFILL_TRANSIENT_SAFETY
        )

    @staticmethod
    def estimate_prompt_kv_bytes(n_tokens):
        return 0

    @staticmethod
    def estimate_resident_kv_bytes(tokens, chunk_tokens=1):
        return int(tokens) * 128 * 1024


def _scheduler(*, ladder: bool) -> Scheduler:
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
    scheduler.memory_monitor = _LadderMonitor()
    scheduler._prefill_width_ladder = ladder
    scheduler._memory_guard_tier = "balanced"
    scheduler._memory_ceiling_bytes = int(84 * GIB)
    scheduler._memory_hard_limit_bytes = int(80 * GIB)
    scheduler._memory_hot_cache_reserved_bytes = int(3.65 * GIB)
    scheduler._prefill_headroom_safety = 0.95
    return scheduler


def _request(total: int, *, request_id: str = "req-ladder") -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=total,
        cached_tokens=0,
        _long_prefill_kv_exact=0,
    )


def _state(request, *, total: int, base_size: int = 0) -> _PrefillState:
    return _PrefillState(
        request=request,
        cache=[],
        tokens_remaining=SimpleNamespace(shape=(1, total)),
        last_token=[1],
        tokens_processed=0,
        base_size=base_size,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=request.num_prompt_tokens,
    )


def _plan(scheduler, *, total, target, current_submit, kv_exact=0, start=0):
    def current_proj(context_tokens):
        return int(current_submit) + scheduler._ladder_creep_bytes(
            context_tokens, start
        )

    return scheduler.plan_prefill(
        SimpleNamespace(request_id="plan"),
        target,
        current_proj,
        start_tokens=start,
        total_tokens=total,
        kv_exact=kv_exact,
    )


def _chunk_peak(scheduler, *, n, cache_tokens, start, current_submit, kv_exact):
    """The plan's own per-chunk frame at a real context."""
    return (
        int(current_submit)
        + scheduler._ladder_creep_bytes(cache_tokens, start)
        + int(kv_exact)
        + scheduler._admission_transient_bound(n, cache_tokens)
    )


def test_the_ladder_takes_the_largest_width_that_fits():
    scheduler = _scheduler(ladder=True)
    plan = _plan(scheduler, total=250_000, target=int(3 * GIB), current_submit=0)

    grid = list(plan.grid)
    # Today's gather-ahead ramp survives: 4096 -> 1024, then 2048.
    assert grid[0] == 1024
    assert grid[1] == 2048
    # The first steady-state chunk takes the widest rung that fits.
    assert grid[2] == 4096
    # As the context grows the widest rung stops fitting and the next one
    # wins: the grid only ever narrows after the ramp.
    assert 3072 in grid
    assert 2048 in grid
    assert all(a >= b for a, b in zip(grid[2:], grid[3:]))
    assert max(grid) == 4096
    assert sum(grid) == 250_000


def test_the_ladder_prefers_4096_when_everything_fits():
    scheduler = _scheduler(ladder=True)
    plan = _plan(scheduler, total=20_000, target=int(10 * GIB), current_submit=0)
    # Everything fits, so the steady state is today's 4096. The ramp is
    # today's too: the setting never widens and never reshapes the first
    # chunks.
    assert list(plan.grid) == [1024, 2048, 4096, 4096, 4096, 4096, 544]


def test_creep_projection_is_linear_and_capped():
    scheduler = _scheduler(ladder=False)
    assert scheduler._ladder_creep_bytes(0, 0) == 0
    # 100k tokens at 0.0053 GiB per 1k.
    assert scheduler._ladder_creep_bytes(100_000, 0) == int(0.53 * GIB)
    # The cap takes over beyond ~679k tokens.
    assert scheduler._ladder_creep_bytes(10_000_000, 0) == int(3.6 * GIB)
    assert scheduler._ladder_creep_bytes(100_000, 90_000) == int(0.053 * GIB)


def test_the_margin_shrinks_the_choice_as_the_target_tightens():
    scheduler = _scheduler(ladder=True)
    loose = _plan(scheduler, total=250_000, target=int(3 * GIB), current_submit=0)
    tight = _plan(scheduler, total=250_000, target=int(1 * GIB), current_submit=0)
    assert loose.grid != tight.grid
    # A tighter target never buys a wider chunk at the same context.
    assert {w for w in tight.grid} <= {w for w in loose.grid} | {2048}


def test_admitted_plan_passes_every_chunk_under_the_projected_creep():
    """The plan's property: if admission admits, every chunk fits the gate.

    The gate's own condition (``_adaptive_chunk_size``) is
    ``current + predicted <= target``; the plan prices the same frame with
    the projected current, the full KV charge and the admission bound (a
    floor on the gate's predictor), so the planned peak can never pass the
    gate's line by what the plan omits.
    """
    scheduler = _scheduler(ladder=True)
    cases = [
        (250_000, int(8 * GIB), 0, 0),
        (250_000, int(10 * GIB), int(2 * GIB), int(1 * GIB)),
        (400_000, int(16 * GIB), int(4 * GIB), int(2 * GIB)),
        (120_000, int(6 * GIB), int(1 * GIB), 0),
    ]
    checked = 0
    for total, target, current_submit, kv_exact in cases:
        plan = _plan(
            scheduler,
            total=total,
            target=target,
            current_submit=current_submit,
            kv_exact=kv_exact,
        )
        if plan.price > target:
            continue
        ctx = 0
        for width in plan.grid:
            peak = _chunk_peak(
                scheduler,
                n=width,
                cache_tokens=ctx,
                start=0,
                current_submit=current_submit,
                kv_exact=kv_exact,
            )
            assert peak <= target, (
                f"admitted plan at {plan.price / GIB:.2f} GiB schedules a "
                f"{width}-token chunk at {ctx} that peaks at {peak / GIB:.2f} "
                f"against {target / GIB:.2f}"
            )
            ctx += width
            checked += 1
    assert checked > 20


def test_the_ladder_off_grid_is_byte_identical_to_todays():
    total = 20_000
    request = _request(total)
    state = _state(request, total=total)
    scheduler = _scheduler(ladder=False)

    assert scheduler._helper_chunk_grid(state) == [
        1024,
        2048,
        4096,
        4096,
        4096,
        4096,
        544,
    ]


def test_the_ladder_on_with_headroom_is_identical_to_todays():
    total = 20_000
    scheduler = _scheduler(ladder=True)
    scheduler._current_usage_bytes = lambda **_: int(1 * GIB)
    scheduler._prefill_peak_target = lambda: int(10 * GIB)
    state = _state(_request(total), total=total)

    assert scheduler._helper_chunk_grid(state) == [
        1024,
        2048,
        4096,
        4096,
        4096,
        4096,
        544,
    ]


def test_submit_carries_the_admission_grid():
    scheduler = _scheduler(ladder=True)
    request = _request(250_000)
    state = _state(request, total=250_000)
    plan = _plan(scheduler, total=250_000, target=int(1 * GIB), current_submit=0)
    request._prefill_width_plan = plan

    grid = scheduler._helper_chunk_grid(state)
    assert tuple(grid) == plan.grid

    # A prefix change between admission and submit invalidates the plan:
    # the submit path re-plans for the actual span instead of trusting it.
    other = _state(_request(249_000), total=249_000, base_size=1000)
    other.request._prefill_width_plan = plan
    scheduler._current_usage_bytes = lambda **_: 0
    scheduler._prefill_peak_target = lambda: int(4 * GIB)
    replanned = scheduler._helper_chunk_grid(other)
    assert sum(replanned) == 249_000
    assert other.request._prefill_width_plan.start_tokens == 1000


def test_target_binding_names_the_binding_term():
    scheduler = _scheduler(ladder=False)
    scheduler._memory_abort_limit_bytes = int(100 * GIB)
    scheduler._prefill_abort_margin = 0.90
    assert scheduler._prefill_target_binding() == "sched_limit_safety"

    scheduler._memory_abort_limit_bytes = int(80 * GIB)
    # 80 GiB x 0.90 = 72 GiB < 80 GiB x 0.95 = 76 GiB.
    assert scheduler._prefill_target_binding() == "abort_cap"


def test_the_peak_is_emitted_once_per_chunk_row(monkeypatch, caplog):
    scheduler = _scheduler(ladder=False)
    request = _request(40_000)
    state = _state(request, total=30_000)
    state.tokens_processed = 10_000
    plan = SimpleNamespace(
        state=state,
        tokens=4096,
        requested_step=4096,
        gathered_core=False,
        qwen4_accounting=False,
        throttled=False,
        started=0.0,
        helper=True,
    )
    monkeypatch.setattr(Scheduler, "_hot_cache_cpu_bytes", lambda self: int(3 * GIB))
    monkeypatch.setattr("omlx.scheduler.mx.get_active_memory", lambda: int(40 * GIB))
    monkeypatch.setattr("omlx.scheduler.mx.get_cache_memory", lambda: int(2 * GIB))
    monkeypatch.setattr("omlx.scheduler.get_phys_footprint", lambda: int(60 * GIB))
    monkeypatch.setattr(
        "omlx.scheduler.unreleased_graphics_bytes", lambda mlx_bytes: int(1 * GIB)
    )
    monkeypatch.setattr(
        Scheduler,
        "_admission_transient_bound",
        lambda self, n, kv_len, gathered_core=False: int(0.75 * GIB),
    )

    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        rows = scheduler._prepare_prefill_chunk_breakdowns([plan])
        assert len(rows) == 1
        rows[0].actual_peak = int(43 * GIB)
        rows[0].phys_peak = int(61 * GIB)
        rows[0].phys_peak_is_new = True
        scheduler._emit_prefill_chunk_breakdowns(rows)

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("long_prefill[chunk]")
    ]
    assert len(lines) == 1
    line = lines[0]
    assert line.count("actual_peak_gib=") == 1
    assert "actual_peak_gib=43.00" in line
    # The comparable delta: peak minus the pre-chunk active (40 GiB).
    assert "actual_transient_gib=3.00" in line
    assert "phys_peak_gib=61.00" in line
    assert "phys_peak_new=yes" in line
    assert "guard_peak_gib=" in line
    assert "target_binding=" in line
    # The pre-chunk snapshot is what the row reports, not the post-forward
    # one: kv_len is the context before this chunk.
    assert "kv_len=10000" in line


def test_the_runner_measures_one_peak_per_emitted_row(monkeypatch, caplog):
    """The forward is bracketed by one reset/read, and the row carries it."""
    scheduler = _scheduler(ladder=False)
    request = _request(40_000)
    state = _state(request, total=30_000)
    state.tokens_processed = 10_000
    plan = SimpleNamespace(
        state=state,
        tokens=4096,
        requested_step=4096,
        gathered_core=False,
        qwen4_accounting=False,
        throttled=False,
        started=0.0,
        helper=True,
    )
    calls = {"reset": 0, "peak": 0}
    monkeypatch.setattr(
        "omlx.scheduler.mx.reset_peak_memory",
        lambda: calls.__setitem__("reset", calls["reset"] + 1),
    )

    def _peak():
        calls["peak"] += 1
        return int(43 * GIB)

    monkeypatch.setattr("omlx.scheduler.mx.get_peak_memory", _peak)
    monkeypatch.setattr(
        "omlx.scheduler.get_lifetime_max_phys_footprint", lambda: int(61 * GIB)
    )
    monkeypatch.setattr(Scheduler, "_hot_cache_cpu_bytes", lambda self: int(3 * GIB))
    monkeypatch.setattr("omlx.scheduler.mx.get_active_memory", lambda: int(40 * GIB))
    monkeypatch.setattr("omlx.scheduler.mx.get_cache_memory", lambda: int(2 * GIB))
    monkeypatch.setattr("omlx.scheduler.get_phys_footprint", lambda: int(60 * GIB))
    monkeypatch.setattr(
        "omlx.scheduler.unreleased_graphics_bytes", lambda mlx_bytes: int(1 * GIB)
    )
    monkeypatch.setattr(
        Scheduler,
        "_admission_transient_bound",
        lambda self, n, kv_len, gathered_core=False: int(0.75 * GIB),
    )
    monkeypatch.setattr(Scheduler, "_forward_prefill_chunk", lambda self, head: None)
    monkeypatch.setattr(
        Scheduler,
        "_chunk_memory_sample",
        staticmethod(lambda: (int(40 * GIB), int(42 * GIB), int(10 * GIB))),
    )
    monkeypatch.setattr(
        Scheduler,
        "_unowned_pool_bytes",
        staticmethod(lambda self, total, pre_pool, post_pool: 0),
    )
    monkeypatch.setattr(
        Scheduler, "_record_chunk_transient", lambda self, *a, **k: None
    )
    monkeypatch.setattr(Scheduler, "_finish_prefill_row", lambda self, plan: None)
    monkeypatch.setattr(Scheduler, "_check_post_prefill_memory", lambda self, **k: None)
    monkeypatch.setattr(Scheduler, "_should_clear_after_chunk", lambda self: False)
    monkeypatch.setattr(Scheduler, "_accrue_decode_debt", lambda self, dt: None)
    monkeypatch.setattr(
        "omlx.scheduler.interrupt_batch_timing", lambda batch_generator: None
    )

    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        scheduler._run_prefill_chunks([plan])

    assert calls == {"reset": 1, "peak": 1}
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("long_prefill[chunk]")
    ]
    assert len(lines) == 1
    assert "actual_peak_gib=43.00" in lines[0]


def _constructed(model_type, *, ladder: bool) -> Scheduler:
    model = MagicMock()
    model.layers = []
    model.model_type = model_type
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=4096,
        chunked_prefill=True,
        prefill_width_ladder=ladder,
        paged_cache_block_size=0,
    )
    return Scheduler(model=model, tokenizer=tokenizer, config=config)


def test_the_ladder_only_applies_to_a_qwen4_helper(monkeypatch):
    """The hard requirement: another model's path cannot move even when on."""
    monkeypatch.delenv("OMLX_PREFILL_WIDTH_LADDER", raising=False)
    assert _constructed("qwen4_moe", ladder=True)._prefill_width_ladder is True
    assert _constructed("llama", ladder=True)._prefill_width_ladder is False
    assert _constructed("qwen4_moe", ladder=False)._prefill_width_ladder is False


def test_short_prompts_log_no_plan():
    scheduler = _scheduler(ladder=True)
    scheduler._current_usage_bytes = lambda **_: 0
    scheduler._prefill_peak_target = lambda: int(4 * GIB)
    request = _request(20_000)
    state = _state(request, total=20_000)
    grid = scheduler._helper_chunk_grid(state)
    assert sum(grid) == 20_000
    assert not hasattr(request, "_long_prefill_plan_logged")
    assert request._prefill_width_plan is not None


def test_a_warm_target_picks_2048_at_980k():
    """The ladder's choice at 980k is a function of the target it is given.

    With the live cold target of the measured run (~71.5 GiB) the plan's own
    frame fits 4096 for the whole prompt; with the warm balanced target the
    same prompt drops to 2048. This is the interaction M2 does not decide:
    the ceiling's sag is §7 of the plan, and the ladder only reports it.
    """
    scheduler = _scheduler(ladder=True)
    # Isolate the limit x safety term; the abort cap is not what is under
    # test (and would bind at 0.90 x the hard limit by default).
    scheduler._memory_abort_limit_bytes = int(200 * GIB)
    request = _request(980_000)
    cold = scheduler._plan_prefill_for_admission(
        request,
        prompt_tokens=980_000,
        cached_tokens=0,
        current=int(22.88 * GIB),
        kv_exact=int(21.31 * GIB),
    )
    assert cold is not None
    assert cold.start_tokens == 0
    assert cold.total_tokens == 979_999
    assert max(cold.grid) == 4096
    # After the gather-ahead ramp every planned chunk is 4096 except the
    # final remainder: 2048 is never a steady-state choice at this target.
    assert all(width == 4096 for width in cold.grid[2:-1])
    assert cold.price <= cold.target

    # 67.37 GiB x 0.95 = 64.0 GiB, the warm balanced target of the run.
    scheduler._memory_hard_limit_bytes = int(67.37 * GIB)
    warm = scheduler._plan_prefill_for_admission(
        request,
        prompt_tokens=980_000,
        cached_tokens=0,
        current=int(22.88 * GIB),
        kv_exact=int(21.31 * GIB),
    )
    assert warm is not None
    assert 2048 in warm.grid
    assert warm.price <= warm.target
    assert warm.price < cold.price


def _measured_scheduler(*, sag_gb: float) -> Scheduler:
    """A scheduler whose live target is the measured 71.52 GiB exactly."""
    scheduler = _scheduler(ladder=True)
    scheduler._memory_abort_limit_bytes = int(200 * GIB)
    scheduler._prefill_headroom_safety = 1.0
    scheduler._memory_hard_limit_bytes = int(71.52 * GIB)
    scheduler._prefill_width_ladder_sag_bytes = int(sag_gb * GIB)
    return scheduler


def _measured_plan(scheduler: Scheduler):
    return scheduler._plan_prefill_for_admission(
        _request(980_221),
        prompt_tokens=980_221,
        cached_tokens=0,
        current=int(22.88 * GIB),
        kv_exact=int(21.31 * GIB),
    )


def test_sag_zero_is_byte_identical_to_the_plan_without_the_forecast():
    plan = _measured_plan(_measured_scheduler(sag_gb=0.0))
    assert plan is not None
    assert plan.target_live == int(71.52 * GIB)
    assert plan.target == plan.target_live
    assert len(plan.grid) == 241
    assert list(plan.grid[2:-1]) == [4096] * 238
    assert plan.grid[-1] == 2300
    assert round(plan.price / GIB, 2) == 69.36


def test_the_sag_forecast_sizes_the_plan_below_the_live_target():
    plan = _measured_plan(_measured_scheduler(sag_gb=8.0))
    assert plan is not None
    # 71.52 - 8.0 = 63.52: 8.0 is the measured 7.57 rounded up, so the plan
    # sits 0.43 GiB below the warm target the run actually saw.
    assert plan.target_live == int(71.52 * GIB)
    assert plan.target == int(63.52 * GIB)
    counts = {width: list(plan.grid).count(width) for width in set(plan.grid)}
    assert counts == {1024: 1, 2048: 55, 4096: 167, 3072: 59, 1276: 1}
    assert round(plan.price / GIB, 2) == 62.99
    assert plan.price <= plan.target


def test_the_unrounded_measured_sag_reproduces_the_warm_row():
    """7.57 GiB, not 8.0, is the sag the measured run actually showed."""
    plan = _measured_plan(_measured_scheduler(sag_gb=7.57))
    assert plan is not None
    assert abs(plan.target - int(63.95 * GIB)) <= 1
    counts = {width: list(plan.grid).count(width) for width in set(plan.grid)}
    assert counts == {1024: 1, 2048: 43, 4096: 172, 3072: 60, 2300: 1}
    assert round(plan.price / GIB, 2) == 63.40
    assert plan.price <= plan.target


def test_the_plan_line_shows_the_live_and_forecast_targets(caplog):
    scheduler = _measured_scheduler(sag_gb=8.0)
    scheduler._current_usage_bytes = lambda **_: int(22.88 * GIB)
    state = _state(_request(40_000), total=40_000)
    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        scheduler._helper_chunk_grid(state)
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("long_prefill[plan]")
    ]
    assert len(lines) == 1
    assert "target_gib=71.52" in lines[0]
    assert "target_plan_gib=63.52" in lines[0]

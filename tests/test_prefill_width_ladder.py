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
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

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

    @staticmethod
    def qwen4_gathered_prefill_route(query_tokens, cache_tokens):
        # Gathered while the context plus query fits the shared budget; the
        # route therefore changes partway through a long plan.
        return int(cache_tokens) + int(query_tokens) < 300_000


def _scheduler(*, ladder: bool, sag_gb: float = 0.0) -> Scheduler:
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
    # Planner fixture: set directly so the arithmetic tests can run at a
    # zero sag. The init-time refusal of ladder-on + sag 0 is exercised
    # through SchedulerConfig in test_enabling_the_ladder_without_a_sag.
    scheduler._prefill_width_ladder_sag_bytes = int(sag_gb * GIB)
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


def _measured_gate_scheduler(sag_gb: float = 7.57) -> Scheduler:
    scheduler = _measured_scheduler(sag_gb=sag_gb)
    # _adaptive_chunk_size returns early unless the soft limit is set.
    scheduler._memory_limit_bytes = int(60 * GIB)
    return scheduler


def _gate_at(scheduler: Scheduler, *, width, ctx, current) -> int:
    scheduler._current_usage_bytes = lambda **_: int(current)
    return scheduler._adaptive_chunk_size(
        width,
        request_id="req-ladder",
        loop_label="chunked_step",
        kv_len=ctx,
        gathered_core=False,
    )


def _drifting_frames(plan, scheduler, drift: int):
    """Yield (ctx, width, current) for the plan at a current drift."""
    ctx = 0
    for width in plan.grid:
        yield (
            ctx,
            width,
            int(plan.current_submit)
            + scheduler._ladder_creep_bytes(ctx, plan.start_tokens)
            + int(plan.kv_exact)
            + int(drift),
        )
        ctx += width


def test_the_admitted_plan_passes_the_real_gate_under_a_drifted_current():
    """Admit => every scheduled chunk survives the real per-chunk gate.

    The gate is ``_adaptive_chunk_size``, the function whose ``allowed < n``
    drops the helper, not the plan's own frame. The actual ``current`` is
    the plan's projection (submit + creep + resident KV) plus the full sag:
    the host is warmer than the plan assumed by every GiB the forecast
    reserved, which is drift the submit-time target could not see.
    """
    scheduler = _measured_gate_scheduler(sag_gb=7.57)
    plan = _measured_plan(scheduler)
    assert plan is not None
    assert plan.price <= plan.target
    drift = int(plan.target_live) - int(plan.target)
    assert drift > 0
    for ctx, width, current in _drifting_frames(plan, scheduler, drift):
        allowed = _gate_at(scheduler, width=width, ctx=ctx, current=current)
        assert allowed == width, (
            f"admitted plan schedules {width} at {ctx}, the gate allows "
            f"{allowed} at current {current / GIB:.2f} GiB"
        )


def test_a_current_drifted_past_the_plans_slack_drops_the_chunk():
    """The counter-case: the same plan DOES drop when the drift is bigger.

    One GiB past the full sag the gate narrows the late wide chunks, which
    is the helper drop the plan exists to avoid: the property test above
    can fail, and today's drop is still the safety net behind it.
    """
    scheduler = _measured_gate_scheduler(sag_gb=7.57)
    plan = _measured_plan(scheduler)
    sag = int(plan.target_live) - int(plan.target)
    dropped = 0
    for ctx, width, current in _drifting_frames(plan, scheduler, sag + GIB):
        if _gate_at(scheduler, width=width, ctx=ctx, current=current) < width:
            dropped += 1
    assert 0 < dropped < len(plan.grid)


def test_the_plan_bound_is_a_floor_on_the_gate_predictor():
    """The plan prices with a bound the gate's predictor cannot undercut.

    ``_ladder_step_price`` uses ``_admission_transient_bound``; the gate
    sizes with ``_predicted_chunk_transient``. The bound is their max with
    the session's observed floor, so pricing with it cannot make the plan
    promise more than the gate will charge. Changing the plan side to the
    smaller function would shrink every measured price.
    """
    scheduler = _scheduler(ladder=False)
    for n, kv in [(256, 0), (1024, 1_024), (2048, 100_000), (4096, 700_000)]:
        bound = scheduler._admission_transient_bound(n, kv)
        predicted = scheduler._predicted_chunk_transient(n, kv)
        assert bound >= predicted

    # The observed-max floor is the case that makes the bound strictly
    # larger: a plan priced with the prediction alone would undercut it.
    def observed_max(gathered_core: bool) -> int:
        return int(2 * GIB)

    scheduler._prefill_transient_tracker.observed_max_bytes_for = observed_max
    assert scheduler._admission_transient_bound(256, 0) >= int(2 * GIB)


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


def _constructed(model_type, *, ladder: bool, sag_gb: float = 8.0) -> Scheduler:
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
        prefill_width_ladder_sag_gb=sag_gb,
        paged_cache_block_size=0,
    )
    return Scheduler(model=model, tokenizer=tokenizer, config=config)


def test_the_ladder_only_applies_to_a_qwen4_helper(monkeypatch):
    """The hard requirement: another model's path cannot move even when on."""
    monkeypatch.delenv("OMLX_PREFILL_WIDTH_LADDER", raising=False)
    assert _constructed("qwen4_moe", ladder=True)._prefill_width_ladder is True
    assert _constructed("llama", ladder=True)._prefill_width_ladder is False
    assert _constructed("qwen4_moe", ladder=False)._prefill_width_ladder is False


def test_enabling_the_ladder_without_a_sag_is_a_startup_error(monkeypatch):
    """Ladder-on with a zero sag is the 2026-12-11 configuration: refuse."""
    monkeypatch.delenv("OMLX_PREFILL_WIDTH_LADDER", raising=False)
    monkeypatch.delenv("OMLX_PREFILL_WIDTH_LADDER_SAG_GB", raising=False)
    with pytest.raises(ValueError, match="prefill_width_ladder_sag_gb"):
        _constructed("qwen4_moe", ladder=True, sag_gb=0.0)
    # The ladder off is unaffected by a zero sag, and a model the ladder
    # does not apply to can still be constructed with one.
    assert (
        _constructed("qwen4_moe", ladder=False, sag_gb=0.0)._prefill_width_ladder
        is False
    )
    assert _constructed("llama", ladder=True, sag_gb=0.0)._prefill_width_ladder is False
    # 8.0 is the window's setting and passes the gate.
    assert _constructed("qwen4_moe", ladder=True, sag_gb=8.0)._prefill_width_ladder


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


def _measured_scheduler(*, sag_gb: float, ladder: bool = True) -> Scheduler:
    """A scheduler whose live target is the measured 71.52 GiB exactly."""
    scheduler = _scheduler(ladder=ladder, sag_gb=sag_gb)
    scheduler._memory_abort_limit_bytes = int(200 * GIB)
    scheduler._prefill_headroom_safety = 1.0
    scheduler._memory_hard_limit_bytes = int(71.52 * GIB)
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
    # Ladder-on with sag 0 is now refused at init (that is the 2026-12-11
    # configuration); the planner itself is still pinned at the f725767d
    # arithmetic, which is what "default 0 is unchanged" means.
    plan = _measured_plan(_measured_scheduler(sag_gb=0.0, ladder=False))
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
    assert "source=submit" in lines[0]
    assert "ladder=4096,3072,2048" in lines[0]
    assert "target_gib=71.52" in lines[0]
    assert "target_plan_gib=63.52" in lines[0]


def test_the_plan_line_reports_the_route_it_priced(caplog):
    """The plan prices with ``request.prompt_cache``; the gate re-derives it."""
    scheduler = _measured_scheduler(sag_gb=8.0)
    scheduler._current_usage_bytes = lambda **_: int(22.88 * GIB)
    state = _state(_request(400_000), total=400_000)
    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        scheduler._helper_chunk_grid(state)
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("long_prefill[plan]")
    ]
    assert len(lines) == 1
    assert "gathered_core=yes" in lines[0]
    match = re.search(r"gathered_chunks=(\d+)/(\d+)", lines[0])
    assert match is not None
    gathered, priced = int(match.group(1)), int(match.group(2))
    # The route changes partway through the plan: some chunks priced
    # gathered, the rest dense. Logging one flag could hide that.
    assert 0 < gathered < priced


def test_a_wide_step_host_keeps_its_width_with_headroom():
    """8192 is the widest rung where the host's step is 8192 (t4's cap)."""
    scheduler = _scheduler(ladder=True)
    assert scheduler._ladder_candidate_widths(8192) == (8192, 4096, 3072, 2048)
    assert scheduler._ladder_candidate_widths(4096) == (4096, 3072, 2048)

    scheduler._qwen4_wide_prefill_step = 8192
    scheduler._qwen4_wide_first_chunk = True
    scheduler._current_usage_bytes = lambda **_: 0
    grid = scheduler._helper_chunk_grid(_state(_request(40_000), total=40_000))
    assert max(grid) == 8192

    # With headroom the ladder is byte-identical to today's wide-step grid.
    off = _scheduler(ladder=False)
    off._qwen4_wide_prefill_step = 8192
    off._qwen4_wide_first_chunk = True
    off._current_usage_bytes = lambda **_: 0
    assert grid == off._helper_chunk_grid(_state(_request(40_000), total=40_000))


def test_admission_admits_a_fitting_plan_and_carries_the_grid():
    scheduler = _measured_gate_scheduler(sag_gb=8.0)
    scheduler._prefill_memory_guard = True
    scheduler._current_usage_bytes = lambda **_: 0
    request = _request(100_000)
    assert scheduler._preflight_memory_check(request) is None
    plan = request._prefill_width_plan
    assert plan is not None
    assert plan.source == "admission"
    assert plan.price <= plan.target
    assert sum(plan.grid) == plan.total_tokens


def test_admission_refuses_a_plan_that_exceeds_its_own_target():
    """plan.price is compared with plan.target, not admission's looser line."""
    scheduler = _measured_gate_scheduler(sag_gb=8.0)
    scheduler._prefill_memory_guard = True
    # The fixture monitor prices ~120 GiB of KV at 980k: even the narrowest
    # ladder width cannot fit the planned target.
    scheduler._current_usage_bytes = lambda **_: 0
    request = _request(980_221)
    rejection = scheduler._preflight_memory_check(request)
    assert rejection is not None
    plan = request._prefill_width_plan
    assert plan is not None
    assert plan.price > plan.target
    assert rejection.estimated_bytes == int(plan.price)
    assert rejection.limit_bytes == int(plan.target)
    assert rejection.estimated_bytes > rejection.limit_bytes
    assert "planned chunk target" in rejection.message

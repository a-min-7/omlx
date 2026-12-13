# SPDX-License-Identifier: Apache-2.0
"""One prefill boundary, and both preflight paths pricing a request the same.

Before #118 the admission rule and the safety cap were scaled from two
different bases (the hard limit and the abort limit) by two independently
editable constants, so the "safety" boundary could sit BELOW the admission
line. Measured 2026-12-09 on production: a safety cap of 51.73 GiB against
an admission line of 57.48 GiB. Once the dynamic ceiling bound, the line
admission used was unreachable and every refusal — a 14-token prompt
included — came from the backstop.

The fix is one boundary: admission takes the abort limit into its own
minimum, and the abort margin inflates the ESTIMATE rather than the wall.
These tests pin the ordering, the reconstruction, and the agreement between
``preflight_or_raise`` (route) and ``_preflight_memory_check`` (scheduling).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx.exceptions import PrefillMemoryExceededError
from omlx.process_memory_enforcer import (
    _HARD_THRESHOLD_BY_TIER,
    _PREFILL_ABORT_MARGIN,
    _PREFILL_HEADROOM_SAFETY,
)
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig

_GB = 1024**3


class _ModelConfig:
    def __init__(self) -> None:
        self.num_hidden_layers = 32
        self.num_key_value_heads = 8
        self.num_attention_heads = 32
        self.head_dim = 192


def _make_scheduler() -> Scheduler:
    model = MagicMock()
    model.layers = []
    model.config = _ModelConfig()
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=2048,
        paged_cache_block_size=0,
    )
    scheduler = Scheduler(model=model, tokenizer=tokenizer, config=config)
    scheduler._prefill_memory_guard = True
    # Keep every term except the ones a test sets out of the arithmetic.
    scheduler._prefill_headroom_safety = 1.0
    return scheduler


def _make_request(prompt_tokens: int = 128) -> Request:
    req = Request(
        request_id="req-boundary",
        prompt=list(range(prompt_tokens)),
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.prompt_token_ids = list(range(prompt_tokens))
    req.num_prompt_tokens = prompt_tokens
    return req


def _price(scheduler: Scheduler, prompt_tokens: int = 128) -> None:
    """Fix the estimate at KV 20 + transient 30 so only the boundary moves."""
    scheduler.memory_monitor.estimate_prefill_peak_bytes = MagicMock(return_value=10)
    scheduler.memory_monitor.estimate_prompt_kv_bytes = MagicMock(return_value=20)
    scheduler._predicted_chunk_transient = MagicMock(return_value=30)
    scheduler._prefill_min_chunk_tokens = 4


def test_the_admission_line_never_sits_above_the_abort_limit():
    """The inversion #118 removes, over every tier and both margin sources.

    Before the fix this fails: admission = hard * headroom (0.97 in
    aggressive) while the abort limit is min(static, metal_cap) * 1.0, so
    with metal_cap at 92.8% of the hard limit the backstop binds first and
    the admission rule is unreachable. The margin source is crossed because
    the class default (0.90 in every tier until the enforcer propagates) is
    the state production was actually in on 2026-12-09.
    """
    for tier in ("safe", "balanced", "aggressive", "custom"):
        for hard_gib in (57.48, 100.0, 128.0):
            for abort_ratio in (0.80, 0.928, 1.0):
                for source in ("class-default", "tier"):
                    scheduler = _make_scheduler()
                    hard = int(hard_gib * _GB)
                    scheduler._memory_hard_limit_bytes = hard
                    scheduler._memory_hard_watermark_bytes = int(
                        hard * _HARD_THRESHOLD_BY_TIER[tier]
                    )
                    scheduler._prefill_headroom_safety = _PREFILL_HEADROOM_SAFETY[tier]
                    abort = int(hard * abort_ratio)
                    scheduler._memory_abort_limit_bytes = abort
                    if source == "tier":
                        scheduler._prefill_abort_margin = _PREFILL_ABORT_MARGIN[tier]
                        scheduler._prefill_abort_margin_source = "tier"
                    else:
                        scheduler._prefill_abort_margin = Scheduler._PREFILL_ABORT_MARGIN
                        scheduler._prefill_abort_margin_source = "class-default"

                    assert scheduler._admission_limit_bytes() <= abort, (
                        tier,
                        hard_gib,
                        abort_ratio,
                        source,
                    )


def test_the_2026_12_09_refusal_is_admitted_at_the_unified_boundary(monkeypatch):
    """Replay of the production numbers, not a synthetic case.

    2026-12-09 12:10: current 63.55 GiB, admission line 57.48 GiB, the
    binding safety cap 51.73 GiB (57.48 x 0.90 — the class-default margin,
    because the enforcer had not propagated a tier), and a hot-cache
    reservation worth 8.00 GiB that the request would release on admission.
    A 14-token prompt was refused for 59 minutes.

    This is ``preflight_or_raise`` by construction; which path produced the
    original refusal cannot be proven from the retained logs, and this test
    does not claim otherwise.
    """
    import omlx.scheduler as scheduler_mod

    limit = int(57.48 * _GB)
    current = int(63.55 * _GB)
    credit = int(8.00 * _GB)

    scheduler = _make_scheduler()
    scheduler._memory_hard_limit_bytes = limit
    scheduler._memory_hard_watermark_bytes = limit
    scheduler._memory_abort_limit_bytes = limit
    scheduler._prefill_abort_margin = Scheduler._PREFILL_ABORT_MARGIN
    scheduler._prefill_abort_margin_source = "class-default"
    _price(scheduler)
    scheduler._releasable_hot_cache_credit = MagicMock(return_value=credit)

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: current)

    # The numbers the old code compared: current + peak against 51.73 GiB.
    old_cap = int(limit * 0.90)
    assert current > old_cap

    # Under the unified boundary the credit the request brings with it
    # closes the gap: 63.55 - 8.00 + a 14-token peak is under 57.48.
    scheduler.preflight_or_raise(num_prompt_tokens=14, request_id="rw-2026-12-09")


def test_both_preflight_paths_agree_on_the_decision_with_a_credit(monkeypatch):
    """The route path and the scheduling path must price one request alike.

    Before #118 only ``preflight_or_raise`` passed the hot-cache credit;
    ``_preflight_memory_check`` let it default to 0, so the same request was
    admitted by one entry point and refused by the other. The agreement is
    asserted on the DECISION and its reason, not on the numbers: a test that
    compared only the numbers would stay green while the two disagreed.
    """
    import omlx.scheduler as scheduler_mod

    credit = 40
    _price(scheduler := _make_scheduler())
    scheduler._memory_hard_limit_bytes = 1_000
    scheduler._memory_hard_watermark_bytes = 1_000
    scheduler._memory_abort_limit_bytes = 100
    scheduler._releasable_hot_cache_credit = MagicMock(return_value=credit)

    # 60 + 50 raw peak: above the 100 line without the credit, under it with.
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 60)

    def route_admits(s: Scheduler) -> bool:
        try:
            s.preflight_or_raise(num_prompt_tokens=128, request_id="agree")
        except PrefillMemoryExceededError:
            return False
        return True

    def scheduling_admits(s: Scheduler) -> bool:
        return s._preflight_memory_check(_make_request(128)) is None

    assert (route_admits(scheduler), scheduling_admits(scheduler)) == (True, True)

    scheduler._releasable_hot_cache_credit = MagicMock(return_value=0)
    assert (route_admits(scheduler), scheduling_admits(scheduler)) == (False, False)

    # The mutation that was live before the fix: the scheduling path does not
    # pass its credit down. Only the scheduling half flips, which is why the
    # agreement has to be asserted rather than assumed.
    mutated = _make_scheduler()
    _price(mutated)
    mutated._memory_hard_limit_bytes = 1_000
    mutated._memory_hard_watermark_bytes = 1_000
    mutated._memory_abort_limit_bytes = 100
    mutated._releasable_hot_cache_credit = MagicMock(return_value=credit)
    mutated._preflight_safety_rejection = _without_credit(mutated)
    honest = _make_scheduler()
    _price(honest)
    honest._memory_hard_limit_bytes = 1_000
    honest._memory_hard_watermark_bytes = 1_000
    honest._memory_abort_limit_bytes = 100
    honest._releasable_hot_cache_credit = MagicMock(return_value=credit)
    assert route_admits(honest) is True
    assert scheduling_admits(mutated) is False


def _without_credit(scheduler: Scheduler):
    """Stand-in for the pre-#118 scheduling path: the credit never arrives."""
    original = Scheduler._preflight_safety_rejection

    def wrapper(*, est, current_usage_bytes, hot_cache_credit=0):
        return original(
            scheduler,
            est=est,
            current_usage_bytes=current_usage_bytes,
            hot_cache_credit=0,
        )

    return wrapper


def test_the_margin_default_is_announced_once(caplog):
    """A silent class-default margin deciding memory policy is the defect."""
    scheduler = _make_scheduler()
    scheduler._memory_hard_limit_bytes = 1_000
    scheduler._memory_abort_limit_bytes = 100

    caplog.set_level("WARNING", logger="omlx.scheduler")
    assert scheduler._effective_abort_margin() == pytest.approx(0.90)
    assert scheduler._effective_abort_margin() == pytest.approx(0.90)
    default_lines = [r for r in caplog.records if "class-default abort margin" in r.message]
    assert len(default_lines) == 1
    assert "0.90" in default_lines[0].getMessage()

    # Once the enforcer propagates the tier, the value is used and nothing
    # is warned about it.
    caplog.clear()
    scheduler._prefill_abort_margin = 0.97
    scheduler._prefill_abort_margin_source = "tier"
    assert scheduler._effective_abort_margin() == pytest.approx(0.97)
    assert not [r for r in caplog.records if "class-default abort margin" in r.message]


def test_an_out_of_range_margin_cannot_loosen_the_estimate(caplog):
    scheduler = _make_scheduler()
    caplog.set_level("WARNING", logger="omlx.scheduler")
    scheduler._prefill_abort_margin = 1.5
    scheduler._prefill_abort_margin_source = "tier"
    assert scheduler._effective_abort_margin() == 1.0
    assert [r for r in caplog.records if "outside" in r.message]


def test_the_safety_check_uses_the_unscaled_abort_limit(monkeypatch):
    """The wall is the abort limit; the margin only inflates the estimate."""
    import omlx.scheduler as scheduler_mod

    scheduler = _make_scheduler()
    scheduler._memory_hard_limit_bytes = 1_000
    scheduler._memory_abort_limit_bytes = 100
    scheduler._prefill_abort_margin = 0.97
    scheduler._prefill_abort_margin_source = "tier"
    _price(scheduler)

    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 60)

    est = scheduler._admission_estimate(
        num_prompt_tokens=128, cached_tokens=0, current=60
    )
    rejection = scheduler._preflight_safety_rejection(
        est=est, current_usage_bytes=60
    )
    assert rejection is not None
    # The wall the message names — and the one that decides — is the abort
    # limit itself, never 97% of it.
    assert rejection.limit_bytes == 100
    assert rejection.raw_peak_bytes == 50
    # 50 / 0.97 = 51.5, truncated: the estimate the guard compared.
    assert rejection.inflated_peak_bytes == 51
    assert rejection.estimated_bytes == 60 + 51


def test_the_refusal_names_the_credit_it_subtracted(monkeypatch):
    """An operator reading the 400 can reconcile it with the process's memory.

    The compared figure is current minus the credit; calling it "current"
    would send them to ``ps`` for a number that is not there (t4, #118).
    """
    import omlx.scheduler as scheduler_mod

    scheduler = _make_scheduler()
    scheduler._memory_hard_limit_bytes = 1_000
    scheduler._memory_abort_limit_bytes = 100
    _price(scheduler)
    scheduler._releasable_hot_cache_credit = MagicMock(return_value=40)

    # 88 - 40 + 55 is over the 100 limit; 88 + 50 - 40 is under it.
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 88)

    with pytest.raises(PrefillMemoryExceededError) as exc:
        scheduler.preflight_or_raise(num_prompt_tokens=128, request_id="credit-msg")

    message = str(exc.value)
    assert "current 88 B, less a 40 B hot-cache credit" in message
    assert "the prefill abort limit is 100 B" in message


def test_a_paused_request_sees_the_same_credit_both_ways(monkeypatch):
    """Eviction asked for by one path is not headroom the other ignores."""
    import omlx.scheduler as scheduler_mod

    scheduler = _make_scheduler()
    scheduler._memory_hard_limit_bytes = 1_000
    scheduler._memory_abort_limit_bytes = 100
    _price(scheduler)
    scheduler._releasable_hot_cache_credit = MagicMock(return_value=40)

    # 88 + 50 - 40 fits the admission line; 88 - 40 + 55 does not fit the
    # abort limit. Only the safety branch can fire here.
    monkeypatch.setattr(scheduler_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(scheduler_mod, "get_phys_footprint", lambda: 88)

    request = _make_request(128)
    scheduler.requests[request.request_id] = request

    with pytest.raises(scheduler_mod._PrefillEvictionNeeded) as exc:
        scheduler._preflight_memory_check(request)

    # 100 line + the 40 the request releases, and the raw peak the record
    # has always reported beside the inflated one.
    assert exc.value.request.reason == "prefill_safety_cap"
    assert exc.value.request.target_cap_bytes == 140
    assert exc.value.request.predicted_transient_bytes == 50
    assert exc.value.request.predicted_transient_inflated_bytes == 55

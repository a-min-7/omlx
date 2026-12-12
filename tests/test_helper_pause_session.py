"""A memory-guard eviction pause must not cost the helper session.

2026-12-12 soak (issue #172): every adaptive-throttle pause dropped the helper
at the raise, and the eviction that followed reported headroom_available with
the session already gone. ``_PrefillEvictionNeeded`` now keeps the helper
attached; the caller keeps the state and requeues the request, so the session
resumes with it. A refusal (``PrefillMemoryExceededError``) still drops.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx.scheduler import (
    Scheduler,
    SchedulerConfig,
    _PrefillEvictionNeeded,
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
    scheduler._memory_hard_limit_bytes = int(80 * GIB)
    scheduler._prefill_headroom_safety = 0.95
    scheduler._memory_abort_limit_bytes = 0
    scheduler._prefill_abort_margin = 0.90
    return scheduler


class _Session:
    def __init__(self):
        self.drops = []

    def drop(self, request_id, reason):
        self.drops.append((request_id, reason))


def _state(session) -> _PrefillState:
    return _PrefillState(
        request=SimpleNamespace(request_id="req-hold"),
        cache=[],
        tokens_remaining=SimpleNamespace(shape=(1, 100_000)),
        last_token=[1],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=100_000,
        helper=SimpleNamespace(session=session, index=0, next_size=lambda: 4096),
    )


def test_an_eviction_pause_keeps_the_helper_session(monkeypatch):
    scheduler = _scheduler()
    session = _Session()
    scheduler._prefill_helper = session
    state = _state(session)
    eviction = SimpleNamespace(
        request_id="req-hold", reason="adaptive_prefill_throttle"
    )

    def raise_eviction(self, n_tokens, **kwargs):
        raise _PrefillEvictionNeeded(eviction)

    monkeypatch.setattr(Scheduler, "_adaptive_chunk_size", raise_eviction)
    monkeypatch.setattr(
        Scheduler, "_qwen4_prefill_accounting_enabled", lambda self: False
    )

    with pytest.raises(_PrefillEvictionNeeded):
        Scheduler._plan_helper_chunk(scheduler, state, 0.0, True)

    assert session.drops == []
    assert state.helper is not None


def test_the_pause_resumes_with_the_same_chunk_request(monkeypatch):
    """No take happened, so the retry must ask for the same (index, start, size).

    The hold is only safe if the paused job is still waiting where the next
    plan looks for it; a future refactor of ``next_size()`` or of the state's
    progress bookkeeping would break that silently.
    """
    import contextlib

    scheduler = _scheduler()
    session = _Session()
    scheduler._prefill_helper = session
    state = _state(session)
    asks = []

    class _Job:
        def take(self, timeout):
            asks.append((state.helper.index, state.tokens_processed))
            return SimpleNamespace(
                index=state.helper.index,
                start=state.tokens_processed,
                size=state.helper.next_size(),
            )

    state.helper.job = _Job()
    state.helper.next_size = lambda: 4096
    eviction = SimpleNamespace(
        request_id="req-hold", reason="adaptive_prefill_throttle"
    )

    def raise_eviction(self, n_tokens, **kwargs):
        raise _PrefillEvictionNeeded(eviction)

    monkeypatch.setattr(Scheduler, "_adaptive_chunk_size", raise_eviction)
    monkeypatch.setattr(
        Scheduler, "_qwen4_prefill_accounting_enabled", lambda self: False
    )
    with pytest.raises(_PrefillEvictionNeeded):
        Scheduler._plan_helper_chunk(scheduler, state, 0.0, True)
    assert asks == []
    assert state.helper is not None

    # The retry: the guard allows the chunk this time, and the job is still
    # waiting at the same position.
    monkeypatch.setattr(Scheduler, "_adaptive_chunk_size", lambda self, n, **k: n)
    monkeypatch.setattr(
        Scheduler,
        "_guard_prefill_chunk_route",
        lambda self, n_tokens, route, **kwargs: (n_tokens, False),
    )
    monkeypatch.setattr(
        "omlx.scheduler.mx.stream", lambda stream: contextlib.nullcontext()
    )
    plan = Scheduler._plan_helper_chunk(scheduler, state, 0.0, True)

    assert plan is not None
    assert asks == [(0, 0)]
    assert plan.tokens == 4096
    assert session.drops == []

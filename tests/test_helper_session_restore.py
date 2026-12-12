# SPDX-License-Identifier: Apache-2.0
"""A released helper session must be re-armed, not silently skipped (#151).

2026-12-12: the helper daemon released an idle session and the manager still
reported ready/working while holding the dead session object. The scheduler
skipped the lazy retry because its slot was not None, so every long prompt ran
here (the last loop=helper rows were at 12:17).
"""

import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from omlx.prefill_helper.manager import PrefillHelperManager
from omlx.scheduler import Scheduler, SchedulerConfig


def _scheduler() -> Scheduler:
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(max_num_seqs=8, prefill_step_size=4096)
    return Scheduler(model=model, tokenizer=tokenizer, config=config)


def test_a_dead_helper_session_is_treated_as_missing():
    scheduler = _scheduler()
    scheduler._prefill_helper = SimpleNamespace(alive=False, accepts=lambda n: False)
    calls = []
    scheduler._prefill_helper_retry = lambda: calls.append(1)

    queued = Scheduler._start_helper_prefill(
        scheduler,
        request=SimpleNamespace(),
        tokens=list(range(10_000)),
        cache=None,
        sampler=None,
        logits_processors=None,
    )

    assert queued is False
    assert calls == [1]


def test_a_live_helper_session_is_not_retried():
    scheduler = _scheduler()
    scheduler._prefill_helper = SimpleNamespace(alive=True, accepts=lambda n: False)
    calls = []
    scheduler._prefill_helper_retry = lambda: calls.append(1)

    queued = Scheduler._start_helper_prefill(
        scheduler,
        request=SimpleNamespace(),
        tokens=list(range(10_000)),
        cache=None,
        sampler=None,
        logits_processors=None,
    )

    assert queued is False
    assert calls == []


def _manager(*, session, state: str = "ready"):
    manager = object.__new__(PrefillHelperManager)
    manager._lock = threading.Lock()
    manager._status = {"state": state, "since": time.time()}
    manager._noted = {}
    manager._commands = queue.Queue()
    manager._session = session
    manager._thread = SimpleNamespace(is_alive=lambda: True)
    manager.model_path = "/models/test"
    manager.node_id = "n"
    return manager


def test_a_dead_session_makes_the_manager_retry_on_use(caplog):
    manager = _manager(session=SimpleNamespace(alive=False), state="ready")
    with caplog.at_level("WARNING", logger="omlx.prefill_helper.manager"):
        manager.retry_if_offline()
    assert manager._commands.get_nowait() == ("tick",)
    # The next occurrence names its own cause instead of being inferred.
    assert "the held session is gone" in caplog.text


def test_the_released_note_does_not_mute_a_genuine_offline_warning(caplog):
    """The released case keys its own note; a real offline still warns."""
    manager = _manager(session=SimpleNamespace(alive=False), state="ready")
    with caplog.at_level("WARNING", logger="omlx.prefill_helper.manager"):
        manager.retry_if_offline()
        manager._session = SimpleNamespace(alive=True)
        manager._status = {"state": "offline", "since": 0.0}
        manager.retry_if_offline()
    released = caplog.text.count("the held session is gone")
    generic = caplog.text.count("is not ready (offline)")
    assert released == 1
    assert generic == 1


def test_a_live_offline_helper_still_waits_the_backoff():
    manager = _manager(session=SimpleNamespace(alive=True), state="offline")
    manager.retry_if_offline()
    assert manager._commands.empty()


def test_an_alive_ready_session_is_not_retried():
    manager = _manager(session=SimpleNamespace(alive=True), state="ready")
    manager.retry_if_offline()
    assert manager._commands.empty()

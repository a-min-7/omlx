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

from omlx.prefill_helper import manager as manager_module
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


# -- #151 recurrence: a helper displaced by another armed model ---------------
#
# 2026-12-12 19:30: Qwen3.6 took helper-a and Qwen4's helper was stood down
# "stopped". The retry gate only retried "offline", and a stand-down leaves the
# worker with wanted=False, so no tick could start it either: every Qwen4
# prompt ran on the host until an operator POSTed retry at 14:15 the next day.


def _session(*, alive=True, name="helper-a", stopped=False, replaced=False):
    client = SimpleNamespace(
        stopped_by_helper=stopped,
        replaced_on_helper=replaced,
        job_count=lambda: 0,
        out_of_memory=False,
        stalled=lambda _seconds: False,
    )
    return SimpleNamespace(
        alive=alive,
        name=name,
        client=client,
        last_error="",
        last_prompt=None,
        pick_layers=lambda: 24,
        close=lambda: None,
        fallbacks=lambda: [],
    )


def _displaced_manager(*, session, node_id="node-displaced", since=None):
    manager = _manager(session=session, state="stopped")
    manager.node_id = node_id
    manager._status = {
        "state": "stopped",
        # A displaced stop is normally old when the next long prompt arrives
        # (the 19:30 stop was read 17 hours later); a fresh one is the
        # ping-pong case and is passed explicitly by its test.
        "since": time.time() - 120 if since is None else since,
        "reason": "helper-a is now helping another model",
        "displaced": True,
    }
    return manager


def _start_worker(manager, *, healthy_session=None):
    """Run the real worker loop with only ``_start`` stubbed.

    The stub publishes a live session and reports ready, which is the step an
    SSH start does; everything after it (the loop, wanted, backoff) is real.
    """
    started = []
    manager.attach = lambda session: None
    manager._save_speeds = lambda *a, **k: None
    manager._process = None
    manager._abort_seq = 0

    def start():
        started.append(1)
        session = healthy_session or _session()
        manager._session = session
        manager.attach(session)
        manager._set("ready", node_id=manager.node_id)

    manager._start = start
    thread = threading.Thread(target=manager._run, daemon=True)
    thread.start()
    # close() and running() read the real thread, as in production.
    manager._thread = thread
    return started, thread


def _wait_state(manager, state, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if manager.status()["state"] == state:
            return True
        time.sleep(0.01)
    return False


def test_a_displaced_helper_re_arms_itself_on_a_long_prompt(caplog):
    """The shape that cost 2,769 requests and 17 hours on 2026-12-12."""
    manager = _displaced_manager(session=None)
    started, _ = _start_worker(manager)
    try:
        with caplog.at_level("INFO", logger="omlx.prefill_helper.manager"):
            manager.retry_if_offline()
            assert _wait_state(manager, "ready")
        assert started == [1]
        assert manager.session_alive() is True
        assert "re-arming on this prompt" in caplog.text
    finally:
        manager.close()


def test_an_operator_stop_is_not_retried_on_use():
    """Deliberate stop stays terminal: only an explicit Retry starts it."""
    manager = _manager(session=None, state="stopped")
    manager.node_id = "node-operator-stop"
    manager._status = {
        "state": "stopped",
        "since": time.time(),
        "reason": "Stopped on helper-a",
    }
    started, _ = _start_worker(manager)
    try:
        manager.retry_if_offline()
        time.sleep(0.1)
        assert started == []
        assert manager.status()["state"] == "stopped"
    finally:
        manager.close()


def test_a_displaced_helper_waits_for_the_other_model_to_let_go(caplog):
    """Never steal: the replacement's live session keeps the stop in place."""
    node = "node-displaced-held"
    holder = _session(name="helper-a")
    manager_module._set_holder(node, holder, model="Qwen3.6-27B-4bit")
    manager = _displaced_manager(session=None, node_id=node)
    try:
        with caplog.at_level("INFO", logger="omlx.prefill_helper.manager"):
            manager.retry_if_offline()
        assert manager._commands.empty()
        assert "waiting for Qwen3.6-27B-4bit to let go" in caplog.text
    finally:
        manager_module._set_holder(node, None, model="")


def test_a_dead_session_under_a_displaced_stop_re_arms(caplog, monkeypatch):
    """The stale branch must not preserve a displaced stop.

    The worker stands the dead session down first (it never starts on its
    own: that is what flapped, see the settle test below), so the re-arm is
    the prompt path once the node has settled.
    """
    monkeypatch.setattr(manager_module, "_DISPLACED_SETTLE_S", 0.05)
    manager = _displaced_manager(
        session=_session(alive=False, stopped=True, replaced=True)
    )
    started, _ = _start_worker(manager)
    try:
        with caplog.at_level("INFO", logger="omlx.prefill_helper.manager"):
            manager.retry_if_offline()  # stands the dead session down
            time.sleep(0.1)
            manager.retry_if_offline()  # settled: re-arms
            assert _wait_state(manager, "ready")
        assert started == [1]
        assert "that model is gone" not in caplog.text
        assert "is now helping another model" in caplog.text
    finally:
        manager.close()


def test_a_dead_displaced_session_waits_while_the_holder_is_live():
    """The worker re-checks the holder before re-arming: no takeover."""
    node = "node-dead-held"
    holder = _session(name="helper-a")
    manager_module._set_holder(node, holder, model="Qwen3.6-27B-4bit")
    displaced = _displaced_manager(
        session=_session(alive=False, stopped=True, replaced=True), node_id=node
    )
    started, _ = _start_worker(displaced)
    since0 = displaced.status()["since"]
    try:
        displaced._commands.put(("retry",))
        deadline = time.time() + 5.0
        # The worker must have processed the retry: it re-records the stop.
        while time.time() < deadline and displaced.status()["since"] <= since0:
            time.sleep(0.01)
        status = displaced.status()
        assert started == []
        assert status["state"] == "stopped"
        # Recorded, so a later long prompt may retry once the holder is gone.
        assert status.get("displaced") is True
    finally:
        displaced.close()
        manager_module._set_holder(node, None, model="")


def test_displacement_reports_a_retryable_stop_and_its_holder():
    """The /health boolean's source: only a displaced stop is reported."""
    node = "node-displacement-report"
    holder = _session(name="helper-a")
    manager_module._set_holder(node, holder, model="Qwen3.6-27B-4bit")
    manager = _displaced_manager(session=None, node_id=node)
    try:
        assert manager.displacement() == {
            "displaced": True,
            "holder": "Qwen3.6-27B-4bit",
        }
    finally:
        manager_module._set_holder(node, None, model="")
    # The holder is gone: still displaced, and a long prompt would re-arm it.
    assert manager.displacement() == {"displaced": True, "holder": None}


def test_an_operator_stop_is_not_reported_as_displaced():
    manager = _manager(session=None, state="stopped")
    manager._status = {
        "state": "stopped",
        "since": time.time(),
        "reason": "Stopped on helper-a",
    }
    assert manager.displacement() == {"displaced": False, "holder": None}
    # A running helper is not displaced either.
    manager._status = {"state": "ready", "since": time.time()}
    assert manager.displacement() == {"displaced": False, "holder": None}


def test_a_fresh_displacement_does_not_re_arm(caplog):
    """The ping-pong pin (2026-12-13, live): a helper that has just lost the
    Mac must not take it back while the displacer is still starting."""
    manager = _displaced_manager(session=None, since=time.time())
    with caplog.at_level("INFO", logger="omlx.prefill_helper.manager"):
        manager.retry_if_offline()
    assert manager._commands.empty()
    assert "letting the Mac settle" in caplog.text


def test_a_displacer_mid_start_keeps_the_re_arm_off(caplog):
    """The holder table is empty for the whole start: the start itself must
    also count as occupied, or the re-arm lands inside that gap."""
    node = "node-mid-start"
    manager = _displaced_manager(session=None, node_id=node)
    with manager_module._NODE_LOCKS_LOCK:
        manager_module._NODE_STARTS[node] = ("Qwen3.6-27B-4bit", time.monotonic())
    try:
        with caplog.at_level("INFO", logger="omlx.prefill_helper.manager"):
            manager.retry_if_offline()
        assert manager._commands.empty()
        assert "letting the Mac settle" in caplog.text
    finally:
        with manager_module._NODE_LOCKS_LOCK:
            manager_module._NODE_STARTS.pop(node, None)


def test_a_settled_free_node_re_arms():
    """And the recovery case: an old stop on a node nobody holds re-arms."""
    manager = _displaced_manager(session=None, since=time.time() - 600)
    manager.retry_if_offline()
    assert manager._commands.get_nowait() == ("retry",)


def test_a_status_without_since_is_not_settled():
    """F4: an unreadable stop time fails closed. Waiting is cheap; flapping
    is not, and a status rebuilt outside _set is a bug, not a free node."""
    manager = _displaced_manager(session=None)
    manager._status = {
        "state": "stopped",
        "reason": "helper-a is now helping another model",
        "displaced": True,
    }
    assert manager._displacement_settled(manager._status) is False
    manager.retry_if_offline()
    assert manager._commands.empty()

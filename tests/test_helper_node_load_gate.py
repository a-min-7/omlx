# SPDX-License-Identifier: Apache-2.0
"""The load gate for a shared Prefill Accelerator node (#177).

Measured 2026-12-12 (#174 v2): an admitted on-demand load of Qwen3.6 while
Qwen4 was serving a 46,300-token helper-backed prefill took the shared helper
from the live request, which dropped to this Mac mid-prefill. These tests pin
the gate: a caller load of a model armed to the same helper node refuses with
a typed retry hint while any helper-backed prefill is live, the serving
request's state is untouched, and the load is admitted once the prefill ends.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omlx.engine_pool import EnginePool
from omlx.exceptions import EnginePoolError, HelperPrefillBusyError
from omlx.prefill_progress import HELPER_DETAIL_PREFIX, get_prefill_tracker

SHARED_NODE = "aaaaaaaa-0000-4000-8000-000000000001"
OTHER_NODE = "bbbbbbbb-0000-4000-8000-000000000002"
REQUEST = "be76c631-1c3b-4a51-96f7-0233dd0089aa"
TOKENS = 46300


def _make_pool(ceiling: int | None = None) -> EnginePool:
    pool = EnginePool()
    if ceiling is None or ceiling <= 0:
        pool._get_final_ceiling = lambda: 0
    else:
        pool._get_final_ceiling = lambda c=int(ceiling): c
    return pool


@pytest.fixture
def two_models(tmp_path):
    for name, size in (("model-a", 1024), ("model-b", 2048)):
        model = tmp_path / name
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model / "model.safetensors").write_bytes(b"0" * size)
    return tmp_path


@pytest.fixture
def tracker():
    live = get_prefill_tracker()
    live.clear()
    yield live
    live.clear()


def _pool_with_serving_model(two_models, *, serving_node=SHARED_NODE, incoming_node=SHARED_NODE):
    pool = _make_pool(ceiling=10 * 1024**3)
    pool.discover_models(str(two_models))
    pool._settings_manager = SimpleNamespace(
        get_settings=lambda model_id: SimpleNamespace(
            prefill_helper_node_id={
                "model-a": serving_node,
                "model-b": incoming_node,
            }.get(model_id)
        )
    )
    serving = pool.get_entry("model-a")
    serving.engine = MagicMock()
    # Not armed: the gate falls back to the settings for the node.
    serving.engine.prefill_helper = None
    return pool, serving


def _start_helper_prefill(tracker, tokens=TOKENS):
    tracker.update(
        REQUEST,
        0,
        tokens,
        "model-a",
        detail=HELPER_DETAIL_PREFIX + "helper-a",
        extra={"prompt_tokens": tokens},
    )


def _load(pool, model_id, **kwargs):
    mock_engine = MagicMock()
    mock_engine.start = AsyncMock()
    with (
        patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
        patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
    ):
        return asyncio.run(pool.get_engine(model_id, **kwargs)), mock_engine


class TestSharedHelperNodeLoadGate:
    def test_same_node_load_refuses_beside_live_helper_prefill(
        self, two_models, tracker
    ):
        """The v2 shape: a 46k helper-backed prefill plus a same-node load."""
        pool, serving = _pool_with_serving_model(two_models)
        _start_helper_prefill(tracker)

        with pytest.raises(HelperPrefillBusyError) as excinfo:
            _load(pool, "model-b")

        error = excinfo.value
        assert isinstance(error, EnginePoolError)
        assert error.model_id == "model-b"
        assert error.node_id == SHARED_NODE
        assert error.serving_model == "model-a"
        assert error.request_id == REQUEST
        assert error.prompt_tokens == TOKENS
        # A retry hint, not a dead end.
        assert "Retry after the prefill finishes" in str(error)
        # The refusal leaves the live request and the serving model alone:
        # no eviction, no unload, the tracker entry untouched so the request
        # keeps running `loop=helper`.
        assert serving.engine is not None
        assert pool.get_entry("model-b").engine is None
        live = tracker.get(REQUEST)
        assert live is not None
        assert live["model_id"] == "model-a"
        assert live["detail"].startswith(HELPER_DETAIL_PREFIX)

    def test_load_admitted_after_the_prefill_finishes(self, two_models, tracker):
        """The same caller retries once the prefill has completed."""
        pool, _serving = _pool_with_serving_model(two_models)
        _start_helper_prefill(tracker)
        with pytest.raises(HelperPrefillBusyError):
            _load(pool, "model-b")

        tracker.update(REQUEST, TOKENS, TOKENS, "model-a")

        _engine, mock_engine = _load(pool, "model-b")
        assert pool.get_entry("model-b").engine is mock_engine

    def test_no_live_helper_prefill_loads_normally(self, two_models, tracker):
        """Negative control: an idle node admits the same load."""
        pool, _serving = _pool_with_serving_model(two_models)

        _engine, mock_engine = _load(pool, "model-b")

        assert pool.get_entry("model-b").engine is mock_engine

    def test_local_prefill_does_not_block(self, two_models, tracker):
        """Only helper-backed prefills count; a host-only one is not displaced."""
        pool, _serving = _pool_with_serving_model(two_models)
        tracker.update(REQUEST, 0, TOKENS, "model-a", detail=None)

        _engine, mock_engine = _load(pool, "model-b")

        assert pool.get_entry("model-b").engine is mock_engine

    def test_different_helper_node_loads_normally(self, two_models, tracker):
        """Qwen3.8's own node (bbbbbbbb) is not the shared one: unaffected."""
        pool, _serving = _pool_with_serving_model(two_models, incoming_node=OTHER_NODE)
        _start_helper_prefill(tracker)

        _engine, mock_engine = _load(pool, "model-b")

        assert pool.get_entry("model-b").engine is mock_engine

    def test_internal_warm_up_is_not_gated(self, two_models, tracker):
        """Only the pinned-model preload opts out; it passes the flag."""
        pool, _serving = _pool_with_serving_model(two_models)
        _start_helper_prefill(tracker)

        _engine, mock_engine = _load(pool, "model-b", _internal_warmup=True)

        assert pool.get_entry("model-b").engine is mock_engine

    def test_pinned_preload_passes_the_opt_out(self, two_models, tracker):
        """The preload is the one path allowed to bypass the gate, by flag."""
        pool, _serving = _pool_with_serving_model(two_models)
        pool.get_entry("model-b").is_pinned = True
        pool.get_engine = AsyncMock()

        asyncio.run(pool.preload_pinned_models())

        pool.get_engine.assert_awaited_once()
        assert pool.get_engine.await_args.kwargs == {"_internal_warmup": True}

    def test_gate_covers_the_first_chunk(self, two_models, tracker):
        """No tracker entry yet (the first chunk is still on the helper): the
        manager's open job is the signal, so a load cannot slip through."""
        pool, serving = _pool_with_serving_model(two_models)
        serving.engine.prefill_helper = SimpleNamespace(
            node_id=SHARED_NODE, live_jobs=lambda: 1
        )

        with pytest.raises(HelperPrefillBusyError) as excinfo:
            _load(pool, "model-b")

        assert excinfo.value.serving_model == "model-a"
        assert "live prefill" in str(excinfo.value)

    def test_unknown_helper_state_refuses(self, two_models, tracker):
        """Fail-closed: an armed manager that cannot report its jobs is busy.

        A manager without live_jobs (older object, a partial mock) must not
        read as idle — in the first-chunk window that zero is the steal.
        """
        pool, serving = _pool_with_serving_model(two_models)
        serving.engine.prefill_helper = SimpleNamespace(node_id=SHARED_NODE)

        with pytest.raises(HelperPrefillBusyError) as excinfo:
            _load(pool, "model-b")

        assert excinfo.value.state_unknown is True
        assert "could not be read" in str(excinfo.value)
        assert pool.get_entry("model-b").engine is None

    def test_raising_job_read_refuses(self, two_models, tracker):
        """A read that raises is unknown, not zero."""
        pool, serving = _pool_with_serving_model(two_models)

        def boom():
            raise RuntimeError("client closed mid-read")

        serving.engine.prefill_helper = SimpleNamespace(
            node_id=SHARED_NODE, live_jobs=boom
        )

        with pytest.raises(HelperPrefillBusyError) as excinfo:
            _load(pool, "model-b")

        assert excinfo.value.state_unknown is True

    def test_a_stale_tracker_entry_stops_counting(self, two_models, tracker):
        """An entry that escaped removal must not refuse loads forever."""
        pool, _serving = _pool_with_serving_model(two_models)
        _start_helper_prefill(tracker)
        # Age the entry past the freshness bound the gate applies.
        tracker._progress[REQUEST]["last_time"] -= 400.0

        _engine, mock_engine = _load(pool, "model-b")

        assert pool.get_entry("model-b").engine is mock_engine

    def test_suffixed_tracker_model_id_still_matches(self, two_models, tracker):
        """BatchedEngine appends ':<signature>' to the scheduler's model name
        for a K2/ANE model; the gate must still see its helper prefill."""
        pool, _serving = _pool_with_serving_model(two_models)
        tracker.update(
            REQUEST,
            0,
            TOKENS,
            "model-a:k2-ane-v2-deadbeef",
            detail=HELPER_DETAIL_PREFIX + "helper-a",
            extra={"prompt_tokens": TOKENS},
        )

        with pytest.raises(HelperPrefillBusyError):
            _load(pool, "model-b")

    def test_a_non_integer_job_count_refuses(self, two_models, tracker):
        """A count that is not an int is unreadable, not zero: the refusal
        must not degrade to a 500 out of get_engine."""
        pool, serving = _pool_with_serving_model(two_models)
        serving.engine.prefill_helper = SimpleNamespace(
            node_id=SHARED_NODE, live_jobs=lambda: "three"
        )

        with pytest.raises(HelperPrefillBusyError) as excinfo:
            _load(pool, "model-b")

        assert excinfo.value.state_unknown is True

    def test_model_without_helper_node_loads_normally(self, two_models, tracker):
        """A model not armed to any node cannot clash with one."""
        pool, _serving = _pool_with_serving_model(two_models, incoming_node=None)
        _start_helper_prefill(tracker)

        _engine, mock_engine = _load(pool, "model-b")

        assert pool.get_entry("model-b").engine is mock_engine


# -- #183: the explicit, logged override for a deliberate swap ----------------


class TestHelperStealOverride:
    def test_the_header_admits_and_both_counters_move(self, two_models, tracker, caplog):
        pool, serving = _pool_with_serving_model(two_models)
        _start_helper_prefill(tracker)

        with caplog.at_level("WARNING", logger="omlx.engine_pool"):
            _engine, mock_engine = _load(
                pool, "model-b", allow_helper_steal=True
            )

        assert pool.get_entry("model-b").engine is mock_engine
        # The preemption is attributable: it names the request it took the
        # accelerator from, so "loud" is testable rather than asserted.
        assert "Preempting the shared prefill helper" in caplog.text
        assert REQUEST in caplog.text
        assert str(TOKENS) in caplog.text
        assert "model-a" in caplog.text
        # The capacity signal stays honest: the refusal happened, an operator
        # overruled it, and the two counters say so.
        block = pool.concurrency_stats()["models"]["model-b"]
        assert block["requests_rejected"] == 1
        assert block["requests_overridden"] == 1
        # The serving request is untouched by the gate itself: it is the load,
        # not the tracker, that preempts, and the fallback path is the
        # scheduler's existing one.
        assert tracker.get(REQUEST) is not None
        assert serving.engine is not None

    @pytest.mark.parametrize("value", [None, "0", "true", "1 ", "TRUE"])
    def test_anything_else_keeps_the_refusal(self, two_models, tracker, value):
        from omlx.prefill_helper.override import allow_helper_steal

        pool, _serving = _pool_with_serving_model(two_models)
        _start_helper_prefill(tracker)

        assert allow_helper_steal(value) is False
        with pytest.raises(HelperPrefillBusyError):
            _load(pool, "model-b", allow_helper_steal=allow_helper_steal(value))

        block = pool.concurrency_stats()["models"]["model-b"]
        assert block["requests_rejected"] == 1  # a refusal is a refusal (#179)
        assert block["requests_overridden"] == 0

    def test_the_flag_is_per_request(self, two_models, tracker):
        """A preceding override does not leave the gate open."""
        pool, _serving = _pool_with_serving_model(two_models)
        _start_helper_prefill(tracker)
        _load(pool, "model-b", allow_helper_steal=True)
        asyncio.run(pool._unload_engine("model-b"))

        # A live prefill again, the same load, no flag this time: refused.
        _start_helper_prefill(tracker)
        with pytest.raises(HelperPrefillBusyError):
            _load(pool, "model-b", allow_helper_steal=False)

    def test_the_override_does_not_bypass_the_memory_refusals(self, two_models, tracker):
        """It loosens the helper gate alone."""
        from omlx.exceptions import ModelTooLargeError

        pool = _make_pool(ceiling=1)
        pool.discover_models(str(two_models))
        pool._settings_manager = SimpleNamespace(
            get_settings=lambda model_id: SimpleNamespace(
                prefill_helper_node_id=SHARED_NODE
            )
        )
        _start_helper_prefill(tracker)

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            with pytest.raises(ModelTooLargeError):
                asyncio.run(pool.get_engine("model-b", allow_helper_steal=True))

        block = pool.concurrency_stats()["models"]["model-b"]
        assert block["requests_rejected"] == 1
        assert block["requests_overridden"] == 0

    def test_a_pointless_override_is_noted_once(self, two_models, tracker, caplog):
        """An operator pointing the flag at a free node should see it — once."""
        pool, _serving = _pool_with_serving_model(two_models)

        with caplog.at_level("INFO", logger="omlx.engine_pool"):
            _load(pool, "model-b", allow_helper_steal=True)
            _load(pool, "model-a", allow_helper_steal=True)

        assert caplog.text.count("was sent for model-b") == 1
        block = pool.concurrency_stats()["models"]["model-b"]
        assert block["requests_rejected"] == 0
        assert block["requests_overridden"] == 0

    def test_the_header_value_is_the_only_switch(self):
        from omlx.prefill_helper.override import allow_helper_steal

        assert allow_helper_steal("1") is True
        for value in (None, "", "0", "true", "1 ", " 1", "TRUE", "yes", "on"):
            assert allow_helper_steal(value) is False

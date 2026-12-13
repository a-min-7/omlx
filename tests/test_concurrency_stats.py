# SPDX-License-Identifier: Apache-2.0
"""/health's per-model concurrency block (#178), for CCR's admission sizing."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omlx.concurrency_stats import ConcurrencyStats
from omlx.engine_pool import EnginePool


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


def _lease(pool, model_id):
    mock_engine = MagicMock()
    mock_engine.start = AsyncMock()
    with (
        patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
        patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
    ):
        asyncio.run(pool.get_engine(model_id, _lease=True))


class TestConcurrencyStats:
    def test_peak_and_served_follow_the_lease(self):
        stats = ConcurrencyStats()
        stats.acquired("m", 1)
        stats.acquired("m", 2)
        stats.acquired("m", 1)
        stats.released("m")

        block = stats.snapshot({"m": 1})
        assert block["models"]["m"] == {
            "in_flight": 1,
            "peak_in_flight": 2,
            "requests_served": 1,
            "requests_rejected": 0,
            "requests_overridden": 0,
        }
        assert isinstance(block["since"], int)

    def test_models_are_isolated_and_loaded_ids_show(self):
        stats = ConcurrencyStats()
        stats.acquired("a", 1)
        stats.released("a")

        block = stats.snapshot({"b": 2}, extra_model_ids=["c"])
        assert block["models"]["a"]["requests_served"] == 1
        assert block["models"]["a"]["in_flight"] == 0
        assert block["models"]["b"] == {
            "in_flight": 2,
            "peak_in_flight": 0,
            "requests_served": 0,
            "requests_rejected": 0,
            "requests_overridden": 0,
        }
        assert block["models"]["c"]["peak_in_flight"] == 0
        assert sorted(block["models"]) == ["a", "b", "c"]


class TestPoolConcurrency:
    def test_two_concurrent_leases_then_release(self, two_models):
        """The acceptance shape: 2 mid-flight -> 0 after, peak 2, served 2."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))

        _lease(pool, "model-a")
        _lease(pool, "model-a")

        mid = pool.concurrency_stats()["models"]["model-a"]
        assert mid == {
            "in_flight": 2,
            "peak_in_flight": 2,
            "requests_served": 0,
            "requests_rejected": 0,
            "requests_overridden": 0,
        }

        asyncio.run(pool.release_engine("model-a"))
        asyncio.run(pool.release_engine("model-a"))

        after = pool.concurrency_stats()["models"]["model-a"]
        assert after == {
            "in_flight": 0,
            "peak_in_flight": 2,
            "requests_served": 2,
            "requests_rejected": 0,
            "requests_overridden": 0,
        }

    def test_counters_survive_an_unload(self, two_models):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        _lease(pool, "model-a")
        asyncio.run(pool.release_engine("model-a"))
        asyncio.run(pool._unload_engine("model-a"))

        block = pool.concurrency_stats()["models"]["model-a"]
        assert block["in_flight"] == 0
        assert block["requests_served"] == 1
        assert block["peak_in_flight"] == 1


# -- requests_rejected (#179): admissions this server refused ---------------


class TestRequestsRejectedCounter:
    def test_a_refused_model_appears_with_no_lease_history(self):
        """A refusal for a model that was never loaded still shows its key."""
        stats = ConcurrencyStats()
        stats.rejected("never-loaded")

        block = stats.snapshot({})
        assert block["models"]["never-loaded"] == {
            "in_flight": 0,
            "peak_in_flight": 0,
            "requests_served": 0,
            "requests_rejected": 1,
            "requests_overridden": 0,
        }

    def test_the_counter_is_per_model_and_additive(self):
        stats = ConcurrencyStats()
        stats.rejected("a")
        stats.rejected("a")
        stats.rejected("b")

        models = stats.snapshot({})["models"]
        assert models["a"]["requests_rejected"] == 2
        assert models["b"]["requests_rejected"] == 1


def _reject(pool, model_id):
    """Run a load expected to be refused; return the exception."""
    with (
        patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
        patch("omlx.engine_pool.get_phys_footprint", return_value=0),
    ):
        with pytest.raises(Exception) as caught:
            asyncio.run(pool.get_engine(model_id))
    return caught.value


class TestPoolRefusalsAreCounted:
    def test_a_too_large_model_counts_one(self, two_models):
        from omlx.exceptions import ModelTooLargeError

        pool = _make_pool(ceiling=1)  # nothing can fit
        pool.discover_models(str(two_models))

        error = _reject(pool, "model-b")

        assert isinstance(error, ModelTooLargeError)
        block = pool.concurrency_stats()["models"]["model-b"]
        assert block["requests_rejected"] == 1
        # The model was never admitted, so it has no lease history.
        assert block["requests_served"] == 0
        assert block["in_flight"] == 0
        assert "model-b" not in pool.get_loaded_model_ids()

    def test_insufficient_memory_counts_one(self, two_models):
        from omlx.exceptions import InsufficientMemoryError

        ceiling = 10 * 1024**3
        pool = _make_pool(ceiling=ceiling)
        pool.discover_models(str(two_models))

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=ceiling),
            patch("omlx.engine_pool.get_phys_footprint", return_value=ceiling),
        ):
            with pytest.raises(InsufficientMemoryError):
                asyncio.run(pool.get_engine("model-a"))

        assert pool.concurrency_stats()["models"]["model-a"]["requests_rejected"] == 1

    def test_a_busy_unload_pending_model_counts_one(self, two_models):
        from omlx.exceptions import ModelBusyError

        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        pool._entries["model-a"].pending_unload_reason = "unload pending"

        error = _reject(pool, "model-a")

        assert isinstance(error, ModelBusyError)
        assert pool.concurrency_stats()["models"]["model-a"]["requests_rejected"] == 1

    def test_the_helper_gate_counts_one(self, two_models):
        from omlx.exceptions import HelperPrefillBusyError

        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        pool._prefill_helper_node = lambda model_id: "node-1"
        pool._live_helper_prefill_on_node = lambda node_id, model_id: (
            "serving-model",
            {"request_id": "req-1", "prompt_tokens": 52000, "jobs_unknown": False},
        )

        error = _reject(pool, "model-a")

        assert isinstance(error, HelperPrefillBusyError)
        assert pool.concurrency_stats()["models"]["model-a"]["requests_rejected"] == 1

    def test_a_successful_load_does_not_count(self, two_models):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))

        _lease(pool, "model-a")

        block = pool.concurrency_stats()["models"]["model-a"]
        assert block["requests_rejected"] == 0
        assert block["requests_served"] == 0  # the lease is still held

    def test_a_refusal_for_one_model_does_not_move_another(self, two_models):
        pool = _make_pool(ceiling=1)
        pool.discover_models(str(two_models))

        _reject(pool, "model-b")

        models = pool.concurrency_stats()["models"]
        assert models["model-b"]["requests_rejected"] == 1
        assert models["model-a"]["requests_rejected"] == 0

    def test_a_busy_reload_as_lm_counts_one(self, two_models):
        """t4's F1: the site, not only the type. Without the call site's
        count the counter silently under-reports a 507 that happened."""
        from omlx.engine_pool import VLMBatchedEngine
        from omlx.exceptions import ModelBusyError

        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        _lease(pool, "model-a")  # in_use = 1: the reload is refused as busy
        pool._entries["model-a"].engine = MagicMock(spec=VLMBatchedEngine)

        with pytest.raises(ModelBusyError):
            asyncio.run(pool.get_engine("model-a", force_lm=True))

        assert pool.concurrency_stats()["models"]["model-a"]["requests_rejected"] == 1

    def test_a_busy_runtime_settings_reload_counts_one(self, two_models):
        from omlx.exceptions import ModelBusyError

        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        _lease(pool, "model-a")
        entry = pool._entries["model-a"]
        pool._engine_runtime_signature = lambda model_id, settings: "sig-new"
        entry.runtime_settings_signature = "sig-old"

        with pytest.raises(ModelBusyError):
            asyncio.run(pool.get_engine("model-a", runtime_settings=object()))

        assert pool.concurrency_stats()["models"]["model-a"]["requests_rejected"] == 1

    def test_a_draft_attach_refusal_counts_one(self, two_models):
        import omlx.engine_pool as engine_pool_mod
        from omlx.exceptions import ModelBusyError

        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        _lease(pool, "model-a")
        entry = pool._entries["model-a"]

        def swap_engine(engine, draft):
            # The engine changed under the attach: the refusal this covers.
            entry.engine = object()

        with patch.object(engine_pool_mod, "attach_specprefill_draft", swap_engine):
            with pytest.raises(ModelBusyError):
                asyncio.run(pool._attach_specprefill_draft(entry, "/draft"))

        assert pool.concurrency_stats()["models"]["model-a"]["requests_rejected"] == 1

    def test_an_admin_reload_busy_is_not_counted(self, two_models):
        """count=False is honoured: the admin path must not inflate (#179)."""
        from omlx.exceptions import ModelBusyError

        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        _lease(pool, "model-a")
        entry = pool._entries["model-a"]

        with pytest.raises(ModelBusyError):
            pool._raise_if_reload_busy(entry, "activate distributed cluster", count=False)

        assert pool.concurrency_stats()["models"]["model-a"]["requests_rejected"] == 0

    def test_the_count_argument_is_required(self, two_models):
        """t4's F1-residual, closed by construction: no caller can inherit a
        default, so the call site always states whether it counts. A pin that
        hard-codes the flag in the test cannot protect the wiring; a required
        keyword means there is no default to inherit."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(two_models))
        entry = pool._entries["model-a"]

        with pytest.raises(TypeError):
            pool._raise_if_reload_busy(entry, "no flag")

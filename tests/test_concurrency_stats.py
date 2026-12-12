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
        }

        asyncio.run(pool.release_engine("model-a"))
        asyncio.run(pool.release_engine("model-a"))

        after = pool.concurrency_stats()["models"]["model-a"]
        assert after == {
            "in_flight": 0,
            "peak_in_flight": 2,
            "requests_served": 2,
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

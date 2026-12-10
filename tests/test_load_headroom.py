# SPDX-License-Identifier: Apache-2.0
"""Load-time prefill headroom (#132, second half).

A load prices one normal prefill chunk with the host guard's own sizing path
(``Scheduler._adaptive_chunk_size``, run as a probe) against the resident set
the load just created. When the guard would not admit that chunk, the load
logs one warning naming the resident models and the shortfall in the guard's
units (tokens), and the same fact is stored on the entry for the load
response and the status row.

The tests drive the real decision site; only the memory probes are patched,
exactly as the chunk-throttle tests do.
"""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omlx.engine_pool import EnginePool
from omlx.scheduler import Scheduler, SchedulerConfig

GIB = 1024**3
MIB = 1024**2
RESIDENT = "Qwen3.6-35B-A3B-oQ4-mtp"


def _scheduler(step_size: int = 4096) -> Scheduler:
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8,
        prefill_step_size=step_size,
        chunked_prefill=True,
        paged_cache_block_size=0,
    )
    return Scheduler(model=model, tokenizer=tokenizer, config=config)


def _guard_at(scheduler: Scheduler) -> None:
    """The same watermarks the chunk-throttle tests use (10 GB soft, 12 GB cap)."""
    scheduler._memory_limit_bytes = 10 * GIB
    scheduler._memory_hard_limit_bytes = 12 * GIB
    scheduler._prefill_safe_zone_ratio = 0.80
    scheduler._prefill_min_chunk_tokens = 32


def _entry(model_id, engine, size_bytes, *, model_type="llm", is_helper=False):
    return SimpleNamespace(
        model_id=model_id,
        engine=engine,
        model_type=model_type,
        is_helper=is_helper,
        actual_size=size_bytes,
        runtime_settle_size=None,
        estimated_size=size_bytes,
        load_headroom=None,
    )


def _pool_with(loaded, resident):
    pool = EnginePool()
    pool._entries = {loaded.model_id: loaded, resident.model_id: resident}
    return pool


def test_a_short_chunk_warns_once_naming_the_resident_model(caplog):
    """No room for one normal chunk: one warning, and headroom says the same."""
    scheduler = _scheduler()
    _guard_at(scheduler)
    loaded = _entry("Qwen4", SimpleNamespace(scheduler=scheduler), 22 * GIB)
    resident = _entry(RESIDENT, SimpleNamespace(scheduler=None), 21 * GIB)
    pool = _pool_with(loaded, resident)

    with (
        patch("omlx.scheduler.get_phys_footprint", return_value=int(10.4 * GIB)),
        patch("omlx.scheduler.mx.get_active_memory", return_value=0) as active,
        caplog.at_level(logging.WARNING, logger="omlx.engine_pool"),
    ):
        EnginePool._record_load_headroom(pool, loaded)

    # Off the MLX executor the guard reads the cached sample, not MLX itself.
    assert active.called is False

    headroom = loaded.load_headroom
    assert headroom["requested_tokens"] == 1024
    assert headroom["allowed_tokens"] == 512
    assert headroom["shortfall_tokens"] == 512
    assert headroom["admits_one_chunk"] is False
    assert [row["model_id"] for row in headroom["resident_models"]] == [RESIDENT]

    warnings = [r for r in caplog.records if "Prefill headroom" in r.getMessage()]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "admits 512 of 1024 tokens" in message
    assert RESIDENT in message
    assert "512 short" in message


def test_a_chunk_that_fits_is_silent(caplog):
    """Room for the chunk: headroom agrees, and nothing is logged."""
    scheduler = _scheduler()
    _guard_at(scheduler)
    loaded = _entry("Qwen4", SimpleNamespace(scheduler=scheduler), 22 * GIB)
    resident = _entry(RESIDENT, SimpleNamespace(scheduler=None), 21 * GIB)
    pool = _pool_with(loaded, resident)

    with (
        patch("omlx.scheduler.get_phys_footprint", return_value=int(5.0 * GIB)),
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        caplog.at_level(logging.WARNING, logger="omlx.engine_pool"),
    ):
        EnginePool._record_load_headroom(pool, loaded)

    headroom = loaded.load_headroom
    assert headroom["requested_tokens"] == 1024
    assert headroom["allowed_tokens"] == 1024
    assert headroom["shortfall_tokens"] == 0
    assert headroom["admits_one_chunk"] is True
    assert not [r for r in caplog.records if "Prefill headroom" in r.getMessage()]


def _mock_model_dir(tmp_path):
    model_dir = tmp_path / "model-a"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (model_dir / "model.safetensors").write_bytes(b"0" * 1024)
    return tmp_path


@pytest.mark.asyncio
async def test_one_warning_per_load_and_requests_do_not_repricing(tmp_path, caplog):
    """A full load warns once; two requests through the engine do not repeat it."""
    pool = EnginePool()
    pool._get_final_ceiling = lambda: 10 * GIB
    pool.discover_models(str(_mock_model_dir(tmp_path)))
    # The #132 shape: a heavy model already resident beside the incoming one.
    resident = _entry(RESIDENT, SimpleNamespace(scheduler=None), 21 * GIB)
    pool._entries[RESIDENT] = resident

    engine = MagicMock()
    engine.start = AsyncMock()
    engine.stop = AsyncMock()
    scheduler = _scheduler()
    _guard_at(scheduler)
    engine.scheduler = scheduler

    def _headroom_warnings():
        return [r for r in caplog.records if "Prefill headroom" in r.getMessage()]

    with (
        patch("omlx.engine_pool.BatchedEngine", return_value=engine),
        patch("omlx.scheduler.get_phys_footprint", return_value=int(10.4 * GIB)),
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        caplog.at_level(logging.WARNING, logger="omlx.engine_pool"),
    ):
        await pool._load_engine("model-a")

        headroom = pool.get_entry("model-a").load_headroom
        assert headroom["admits_one_chunk"] is False
        assert headroom["allowed_tokens"] == 512
        assert [row["model_id"] for row in headroom["resident_models"]] == [RESIDENT]
        assert len(_headroom_warnings()) == 1

        await pool.get_engine("model-a")
        await pool.get_engine("model-a")

    assert len(_headroom_warnings()) == 1


def test_the_second_half_of_the_decision_site_can_refuse(caplog):
    """Speed priority skips the adaptive shrink; the safety guard still refuses.

    Before the change the load price stopped at _adaptive_chunk_size, which in
    speed-priority mode returns the requested chunk untouched — a load could
    report headroom while admission had already dropped the helper.
    """
    scheduler = _scheduler()
    _guard_at(scheduler)
    scheduler._prefill_speed_priority = True

    with (
        patch.object(
            scheduler, "_admission_transient_bound", return_value=int(2 * GIB)
        ),
        patch("omlx.scheduler.get_phys_footprint", return_value=int(10.4 * GIB)),
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
        caplog.at_level(logging.WARNING, logger="omlx.scheduler"),
    ):
        headroom = scheduler.prefill_load_headroom()

    assert headroom["admits_one_chunk"] is False
    assert headroom["allowed_tokens"] == 0
    # A probe is silent: the guard's refusal diagnostics stay for real requests.
    assert not [r for r in caplog.records if "[guard:" in r.getMessage()]


def test_the_second_half_shrinks_under_speed_priority():
    """The safety guard's shrink is the load-time answer, not the adaptive one."""
    scheduler = _scheduler()
    _guard_at(scheduler)
    scheduler._prefill_speed_priority = True

    with (
        patch.object(
            scheduler,
            "_predicted_chunk_transient",
            side_effect=lambda n, kv_len=0, gathered_core=False: n * 2 * MIB,
        ),
        patch("omlx.scheduler.get_phys_footprint", return_value=int(10.4 * GIB)),
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
    ):
        headroom = scheduler.prefill_load_headroom()

    # cap = 12 GiB x 0.90 = 10.8 GiB; current 10.4 GiB leaves 0.4 GiB, which
    # at 2 MiB/token is 192 tokens on the 32-token grid.
    assert headroom["requested_tokens"] == 1024
    assert headroom["allowed_tokens"] == 192
    assert headroom["admits_one_chunk"] is False


def test_a_cold_prompt_is_boundary_clamped_when_the_cache_needs_snapshots():
    """The price is the chunk admission would request, block clamp included."""
    scheduler = _scheduler()
    _guard_at(scheduler)
    scheduler.config.paged_cache_block_size = 256
    scheduler.block_aware_cache = object()
    scheduler._model_has_unreconstructible_cache = lambda: False

    with (
        patch("omlx.scheduler.make_prompt_cache", return_value=[]),
        patch("omlx.scheduler._prompt_cache_needs_snapshots", return_value=True),
        patch("omlx.scheduler.get_phys_footprint", return_value=int(5.0 * GIB)),
        patch("omlx.scheduler.mx.get_active_memory", return_value=0),
    ):
        headroom = scheduler.prefill_load_headroom()

    assert headroom["requested_tokens"] == 256
    assert headroom["admits_one_chunk"] is True

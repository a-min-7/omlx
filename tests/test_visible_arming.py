# SPDX-License-Identifier: Apache-2.0
"""#79: a lost arming is visible -- settings state, load line, save transition."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx.admin.routes import _log_arming_save
from omlx.engine_pool import EnginePool
from omlx.model_settings import ModelSettings, ModelSettingsManager


@pytest.fixture
def manager(tmp_path):
    settings = ModelSettingsManager(tmp_path)
    settings.set_settings(
        "armed",
        ModelSettings(prefill_helper_node_id="node-a", prefill_helper_layers=24),
    )
    settings.set_settings(
        "auto", ModelSettings(prefill_helper_node_id="node-a", prefill_helper_layers=None)
    )
    settings.set_settings(
        "misconfigured",
        ModelSettings(prefill_helper_node_id=None, prefill_helper_layers=8),
    )
    return settings


class TestArmingState:
    def test_armed_with_layers(self, manager):
        state = manager.arming_state("armed")
        assert state["armed"] is True
        assert state["node_id"] == "node-a"
        assert state["layers"] == 24
        assert state["settings_path"].endswith("model_settings.json")
        assert isinstance(state["file_mtime"], int)
        assert "misconfigured" not in state

    def test_node_without_layers_is_auto_not_an_error(self, manager):
        state = manager.arming_state("auto")
        assert state["armed"] is True
        assert state["layers"] == "auto"
        assert "misconfigured" not in state

    def test_layers_without_node_is_named(self, manager):
        state = manager.arming_state("misconfigured")
        assert state["armed"] is False
        assert state["misconfigured"] == "prefill_helper_layers set without a node"

    def test_unarmed_model(self, manager):
        state = manager.arming_state("never-saved")
        assert state == {
            "armed": False,
            "node_id": None,
            "layers": None,
            "settings_path": state["settings_path"],
            "file_mtime": state["file_mtime"],
        }

    def test_stat_file_false_skips_the_stat(self, manager):
        assert "file_mtime" not in manager.arming_state("armed", stat_file=False)


class TestArmingReport:
    def test_agrees_is_none_without_a_manager(self, manager):
        pool = EnginePool()
        pool._settings_manager = manager
        report = pool.arming_report("armed")
        assert report["armed"] is True
        assert report["agrees"] is None
        assert report["manager_node_id"] is None

    def test_agrees_compares_the_manager_node(self, manager):
        pool = EnginePool()
        pool._settings_manager = manager
        entry = SimpleNamespace(engine=MagicMock())
        entry.engine.prefill_helper = SimpleNamespace(node_id="node-a")
        pool._entries["armed"] = entry
        assert pool.arming_report("armed")["agrees"] is True
        entry.engine.prefill_helper = SimpleNamespace(node_id="node-b")
        assert pool.arming_report("armed")["agrees"] is False


class TestLoadLine:
    def test_armed_load_line(self, manager, caplog):
        pool = EnginePool()
        pool._settings_manager = manager
        with caplog.at_level(logging.INFO):
            pool._log_arming("armed")
        text = caplog.text
        assert "prefill helper: armed node=node-a layers=24 for armed" in text
        assert "model_settings.json" in text and "file mtime" in text
        assert "intent at load" in text

    def test_not_armed_load_line(self, manager, caplog):
        pool = EnginePool()
        pool._settings_manager = manager
        with caplog.at_level(logging.INFO):
            pool._log_arming("never-saved")
        assert "prefill helper: not armed for never-saved" in caplog.text

    def test_misconfigured_load_line_is_a_warning(self, manager, caplog):
        pool = EnginePool()
        pool._settings_manager = manager
        with caplog.at_level(logging.WARNING):
            pool._log_arming("misconfigured")
        assert "MISCONFIGURED" in caplog.text
        assert "runs host-only" in caplog.text


class TestSaveTransition:
    def test_transition_logs_old_and_new(self, manager, caplog):
        before = ("node-a", 24)
        after = SimpleNamespace(prefill_helper_node_id="node-b", prefill_helper_layers=16)
        with caplog.at_level(logging.INFO):
            _log_arming_save("m", before, after, manager)
        assert "node node-a -> node-b, layers 24 -> 16" in caplog.text
        assert "file mtime" in caplog.text

    def test_unchanged_save_logs_nothing(self, manager, caplog):
        before = ("node-a", 24)
        after = SimpleNamespace(prefill_helper_node_id="node-a", prefill_helper_layers=24)
        with caplog.at_level(logging.INFO):
            _log_arming_save("m", before, after, manager)
        assert caplog.text == ""

    def test_drop_is_a_warning(self, manager, caplog):
        before = ("node-a", 24)
        after = SimpleNamespace(prefill_helper_node_id=None, prefill_helper_layers=None)
        with caplog.at_level(logging.INFO):
            _log_arming_save("m", before, after, manager)
        assert "arming changed by settings save" in caplog.text
        assert "node none" not in caplog.text  # old node still named
        assert "node-a -> none" in caplog.text

    def test_silent_null_names_the_model_and_old_node(self, manager, caplog):
        before = ("node-a", 24)
        after = SimpleNamespace(prefill_helper_node_id=None, prefill_helper_layers=24)
        with caplog.at_level(logging.WARNING):
            _log_arming_save(
                "safe-model",
                before,
                after,
                manager,
                silent_null=True,
                silent_null_reason="the model's stage adapter does not serve the helper",
            )
        assert "arming dropped for safe-model" in caplog.text
        assert "node-a" in caplog.text
        assert "does not serve the helper" in caplog.text


class TestHealthArming:
    @pytest.mark.asyncio
    async def test_health_carries_armed_and_running(self, manager):
        from fastapi import Response

        from omlx import server as server_mod

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = ["armed"]
        entry = SimpleNamespace(engine=MagicMock())
        entry.engine.prefill_helper = SimpleNamespace(
            node_id="node-a", session_alive=lambda: True, live_jobs=lambda: 3
        )
        pool.get_entry.return_value = entry
        old_pool, old_sm = (
            server_mod._server_state.engine_pool,
            server_mod._server_state.settings_manager,
        )
        try:
            server_mod._server_state.engine_pool = pool
            server_mod._server_state.settings_manager = manager
            body = await server_mod.health(Response())
        finally:
            server_mod._server_state.engine_pool = old_pool
            server_mod._server_state.settings_manager = old_sm
        assert body["prefill_helper_armed"] == {"armed": True}
        assert body["prefill_helper_running"] == {
            "armed": {
                "session_alive": True,
                "jobs": 3,
                "displaced": False,
                "holder": None,
            }
        }

    @pytest.mark.asyncio
    async def test_armed_and_running_are_distinguishable(self, manager):
        """A model can be armed while its helper is stopped -- the two keys
        must say so separately (#79)."""
        from fastapi import Response

        from omlx import server as server_mod

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = ["armed"]
        entry = SimpleNamespace(engine=MagicMock())
        entry.engine.prefill_helper = SimpleNamespace(
            node_id=None, session_alive=lambda: False, live_jobs=lambda: 0
        )
        pool.get_entry.return_value = entry
        old_pool, old_sm = (
            server_mod._server_state.engine_pool,
            server_mod._server_state.settings_manager,
        )
        try:
            server_mod._server_state.engine_pool = pool
            server_mod._server_state.settings_manager = manager
            body = await server_mod.health(Response())
        finally:
            server_mod._server_state.engine_pool = old_pool
            server_mod._server_state.settings_manager = old_sm
        assert body["prefill_helper_armed"] == {"armed": True}
        # The manager's self-reported state says "stopped", but the live facts
        # are what a watchdog reads: a dead session and no jobs (#151).
        assert body["prefill_helper_running"] == {
            "armed": {
                "session_alive": False,
                "jobs": 0,
                "displaced": False,
                "holder": None,
            }
        }

    @pytest.mark.asyncio
    async def test_a_displaced_stop_is_distinguishable_from_a_terminal_one(
        self, manager
    ):
        """#151: both stops read the same in `reason`; only the flag separates a
        retry-in-waiting from one that stays down until an operator acts."""
        from fastapi import Response

        from omlx import server as server_mod

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = ["armed"]
        entry = SimpleNamespace(engine=MagicMock())
        entry.engine.prefill_helper = SimpleNamespace(
            node_id="node-a",
            session_alive=lambda: False,
            live_jobs=lambda: 0,
            displacement=lambda: {
                "displaced": True,
                "holder": "Qwen3.6-27B-4bit",
            },
        )
        pool.get_entry.return_value = entry
        old_pool, old_sm = (
            server_mod._server_state.engine_pool,
            server_mod._server_state.settings_manager,
        )
        try:
            server_mod._server_state.engine_pool = pool
            server_mod._server_state.settings_manager = manager
            body = await server_mod.health(Response())
        finally:
            server_mod._server_state.engine_pool = old_pool
            server_mod._server_state.settings_manager = old_sm
        assert body["prefill_helper_running"] == {
            "armed": {
                "session_alive": False,
                "jobs": 0,
                "displaced": True,
                "holder": "Qwen3.6-27B-4bit",
            }
        }

    @pytest.mark.asyncio
    async def test_a_failing_displacement_nulls_only_its_own_entry(self, manager):
        """t4's F3: the guard around displacement() is untested otherwise, and
        moving the call back above the try keeps every other test green."""
        from fastapi import Response

        from omlx import server as server_mod

        def boom():
            raise RuntimeError("boom")

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = ["boom-model", "ok-model"]
        loud = SimpleNamespace(engine=MagicMock())
        loud.engine.prefill_helper = SimpleNamespace(
            node_id="node-a",
            session_alive=lambda: False,
            live_jobs=lambda: 0,
            displacement=boom,
        )
        quiet = SimpleNamespace(engine=MagicMock())
        quiet.engine.prefill_helper = SimpleNamespace(
            node_id="node-b",
            session_alive=lambda: True,
            live_jobs=lambda: 1,
            displacement=lambda: {"displaced": False, "holder": None},
        )
        pool.get_entry.side_effect = {"boom-model": loud, "ok-model": quiet}.get
        old_pool, old_sm = (
            server_mod._server_state.engine_pool,
            server_mod._server_state.settings_manager,
        )
        try:
            server_mod._server_state.engine_pool = pool
            server_mod._server_state.settings_manager = manager
            body = await server_mod.health(Response())
        finally:
            server_mod._server_state.engine_pool = old_pool
            server_mod._server_state.settings_manager = old_sm
        assert body["prefill_helper_running"]["boom-model"] is None
        assert body["prefill_helper_running"]["ok-model"] == {
            "session_alive": True,
            "jobs": 1,
            "displaced": False,
            "holder": None,
        }


class TestSilentNullWiring:
    """The route's silent-null detection itself, not only the logging branch.

    t4's A-1: the first version's condition could never be true (dropped_helper
    implies the field is in sent), so the WARNING was dead code. These pin the
    decision function and its hand-off to the logger.
    """

    def test_reason_when_the_field_is_sent_on_an_unsupported_adapter(self):
        from omlx.admin.routes import _silent_null

        assert _silent_null(
            {"prefill_helper_node_id"}, False, "node-a", "node-old"
        ) == "the model's stage adapter does not serve the helper"

    def test_no_reason_for_a_deliberate_unarm(self):
        from omlx.admin.routes import _silent_null

        # The field is sent as null: the operator asked for no node.
        assert _silent_null({"prefill_helper_node_id"}, False, None, "node-old") is None

    def test_no_reason_when_the_adapter_supports_the_helper(self):
        from omlx.admin.routes import _silent_null

        assert _silent_null({"prefill_helper_node_id"}, True, "node-a", "node-old") is None

    def test_no_reason_when_the_field_is_not_sent(self):
        from omlx.admin.routes import _silent_null

        assert _silent_null({"enable_thinking"}, False, None, None) is None

    def test_no_reason_when_nothing_was_armed_to_drop(self):
        from omlx.admin.routes import _silent_null

        # A never-armed model: the save is a no-op, nothing to warn about.
        assert _silent_null({"prefill_helper_node_id"}, False, "node-a", None) is None

    def test_the_reason_reaches_the_warning(self, manager, caplog):
        from omlx.admin.routes import _silent_null

        reason = _silent_null({"prefill_helper_node_id"}, False, "node-a", "node-a")
        after = SimpleNamespace(prefill_helper_node_id=None, prefill_helper_layers=None)
        with caplog.at_level(logging.WARNING):
            _log_arming_save(
                "safe-model",
                ("node-a", 24),
                after,
                manager,
                silent_null=reason is not None,
                silent_null_reason=reason,
            )
        assert "arming dropped for safe-model" in caplog.text
        assert "does not serve the helper" in caplog.text

# SPDX-License-Identifier: Apache-2.0
"""#91/#86: one status shape in every state, and three fields that misled.

#91: ``helper_status`` has two producers (the loaded model's manager and the
copy made before it loads) plus an unloaded fallback, and their key sets
differed -- the manager added its measured fields only while ``ready``, so a
reader that looked before a load or after a stop saw none of them. Every
state now carries the same stable keys, null where the state cannot know
them, and all four routes return them.

#86: ``last_prompt.seconds`` is the session's span, not the helper's share;
a completed prompt says whether it was the session's first (cold); and the
settings save -- the arm endpoint -- says whether it actually re-armed.
"""

import copy
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.admin import routes as admin_routes
from omlx.model_settings import ModelSettings
from omlx.prefill_helper import manager as helper_manager
from omlx.prefill_helper import routes as helper_routes
from omlx.prefill_helper.manager import FilePrep, PrefillHelperManager
from omlx.prefill_helper.session import PrefillHelperSession

# The keys every state must carry (#91).
_STABLE = {
    "state",
    "node_id",
    "since",
    "layers",
    "last_prompt",
    "out_of_memory",
    "fallbacks",
}


def _client(entries):
    helper_routes.set_engine_pool_getter(
        lambda: SimpleNamespace(
            get_entry=entries.get,
            _settings_manager=SimpleNamespace(
                get_settings=lambda _: SimpleNamespace(prefill_helper_node_id=None)
            ),
        )
    )
    app = FastAPI()
    app.include_router(helper_routes.router)
    return TestClient(app)


def _admin_status(entries, model_id):
    pool = SimpleNamespace(get_entry=entries.get)
    with patch("omlx.admin.routes._get_engine_pool", return_value=pool):
        return admin_routes._prefill_helper_status(model_id)


def _ready_manager():
    """A manager whose status is the ready shape, health fields included."""
    return SimpleNamespace(
        status=lambda: {
            "state": "ready",
            "node_id": "studio",
            "since": 1.0,
            "held": 24,
            "layers": 12,
            "last_prompt": {"tokens": 13944, "seconds": 6.33, "at": 1.0, "cold": False},
            "out_of_memory": False,
            "fallbacks": {"count": 0, "last_reason": None},
        },
        copy_files=lambda: None,
        retry=lambda: None,
        stop=lambda: None,
    )


class TestOneShapeInEveryState:
    """#91: the stable keys are present however the model happens to be."""

    def test_the_four_routes_agree_on_the_key_set(self):
        # A stopped helper, not a ready one: the manager's own dict carries
        # no health fields in this state, so a route that returned it raw
        # would disagree with the serializer -- which is the defect (#91).
        stopped = SimpleNamespace(
            status=lambda: {
                "state": "stopped",
                "node_id": "studio",
                "since": 2.0,
                "reason": "Stopped on studio",
            },
            copy_files=lambda: None,
            retry=lambda: None,
            stop=lambda: None,
        )
        entries = {
            "loaded": SimpleNamespace(engine=SimpleNamespace(prefill_helper=stopped)),
        }
        client = _client(entries)
        base = "/admin/api/prefill-helper"
        statuses = [
            client.get(f"{base}/models/loaded").json(),
            client.post(f"{base}/models/loaded/check").json(),
            client.post(f"{base}/models/loaded/copy").json(),
            _admin_status(entries, "loaded"),
        ]
        key_sets = [set(status) for status in statuses]
        assert key_sets[0] == key_sets[1] == key_sets[2] == key_sets[3]
        assert _STABLE <= key_sets[0]

    def test_a_ready_model_carries_the_measured_fields(self):
        # The control: a ready helper already reported these, so this passes
        # on both sides of the change. It pins that the values still arrive.
        entries = {
            "loaded": SimpleNamespace(engine=SimpleNamespace(prefill_helper=_ready_manager())),
        }
        status = _client(entries).get("/admin/api/prefill-helper/models/loaded").json()
        assert status["layers"] == 12
        assert status["last_prompt"]["tokens"] == 13944
        assert status["out_of_memory"] is False
        assert status["fallbacks"] == {"count": 0, "last_reason": None}

    def test_a_state_that_cannot_report_health_carries_the_keys_as_null(self):
        manager = SimpleNamespace(
            status=lambda: {
                "state": "stopped",
                "node_id": "studio",
                "since": 2.0,
                "reason": "Stopped on studio",
                "displaced": True,
            }
        )
        entries = {"m": SimpleNamespace(engine=SimpleNamespace(prefill_helper=manager))}
        status = _client(entries).get("/admin/api/prefill-helper/models/m").json()
        assert _STABLE <= set(status)
        for key in ("layers", "last_prompt", "out_of_memory", "fallbacks"):
            assert status[key] is None
        # A field that may exist only in some states stays, because it carries
        # the state-specific fact rather than a health measurement.
        assert status["reason"] == "Stopped on studio"

    def test_the_unloaded_fallback_carries_the_same_keys(self):
        entries = {"idle": SimpleNamespace(engine=None, model_path="/models/idle")}
        status = _client(entries).get("/admin/api/prefill-helper/models/idle").json()
        assert set(status) == _STABLE
        assert status["state"] == "unloaded"
        assert all(status[key] is None for key in _STABLE - {"state"})

    def test_a_copy_before_the_load_carries_the_same_keys(self):
        prep = SimpleNamespace(
            status=lambda: {
                "state": "files_ready",
                "node_id": "studio",
                "since": 3.0,
                "held": 12,
            }
        )
        entries = {"copying": SimpleNamespace(engine=None, model_path="/models/c")}
        with patch.object(helper_routes, "file_prep", lambda _path: prep):
            status = _client(entries).get("/admin/api/prefill-helper/models/copying").json()
        assert _STABLE <= set(status)
        assert status["state"] == "files_ready"
        assert status["held"] == 12
        assert status["layers"] is None and status["fallbacks"] is None

    def test_the_admin_entry_gets_the_same_shape_before_the_load(self):
        entries = {"idle": SimpleNamespace(engine=None, model_path="/models/idle")}
        status = _admin_status(entries, "idle")
        assert set(status) == _STABLE


class TestTheProducersCarryTheStableKeys:
    """#91: nulls in the serializer do not help if a writer drops a key."""

    def test_the_manager_names_its_node_in_every_state(self):
        manager = object.__new__(PrefillHelperManager)
        manager.node_id = "studio"
        manager._status = {"state": "off"}
        manager._session = None
        manager._lock = threading.Lock()
        for state, fields in (
            ("off", {}),
            ("error", {"reason": "no gpu"}),
            ("offline", {"reason": "ssh failed"}),
        ):
            manager._set(state, **fields)
            assert manager.status()["node_id"] == "studio"
            assert manager.status()["state"] == state

    def test_a_copy_timestamps_its_state(self):
        prep = object.__new__(FilePrep)
        prep.node_id = "studio"
        prep._status = {"state": "connecting"}
        prep._lock = threading.Lock()
        prep._set("files_ready", held=12)
        status = prep.status()
        assert status["node_id"] == "studio"
        assert status["since"] > 0


def _session():
    return PrefillHelperSession(
        SimpleNamespace(info={}),
        adapter=None,
        lm=None,
        layers=4,
        name="helper",
        work=[1.0] * 10,
    )


class TestTheLastPromptRow:
    """#86: the span is the session's, and a cold row says so."""

    def test_the_first_completed_prompt_is_cold_and_later_ones_are_not(self):
        session = _session()
        session.finish("r1", 13944, 10.881)
        assert session.last_prompt["cold"] is True
        assert session.last_prompt["tokens"] == 13944
        assert session.last_prompt["seconds"] == 10.881
        session.finish("r2", 13944, 10.721)
        assert session.last_prompt["cold"] is False

    def test_a_re_arm_makes_the_next_prompt_cold_again(self):
        old, new = _session(), _session()
        old.finish("r1", 100, 1.0)
        old.finish("r2", 100, 1.0)
        assert old.last_prompt["cold"] is False
        # A re-arm builds a new session, so its first prompt is cold.
        new.finish("r3", 100, 10.9)
        assert new.last_prompt["cold"] is True

    def test_a_prompt_that_falls_back_does_not_clear_the_marker(self):
        session = _session()
        session.drop("r1", "the accelerator was turned off")
        assert session.last_prompt is None
        session.finish("r2", 100, 10.9)
        assert session.last_prompt["cold"] is True

    def test_the_row_offers_no_per_stage_seconds(self):
        session = _session()
        session.finish("r1", 100, 7.5)
        # The span is all the client reports; a helper-only or host-only
        # share would be a number nothing measured (#86).
        assert set(session.last_prompt) == {"tokens", "seconds", "at", "cold"}


class TestTheArmEndpointSaysWhatItDid:
    """#86: a re-POST of the same layers is a no-op, and says so."""

    def test_an_unchanged_save_is_a_no_op_in_the_response_and_the_log(self, caplog):
        change = admin_routes._arming_change(("wangfu", 24), "wangfu", 24)
        assert change["action"] == "unchanged"
        assert change["re_arm_requested"] is False
        assert change["before"] == change["after"] == {"node_id": "wangfu", "layers": 24}
        manager = MagicMock()
        manager.settings_file = None
        with caplog.at_level(logging.INFO):
            admin_routes._log_arming_save(
                "m",
                ("wangfu", 24),
                SimpleNamespace(
                    prefill_helper_node_id="wangfu", prefill_helper_layers=24
                ),
                manager,
            )
        assert "arming changed by settings save" not in caplog.text

    def test_a_changed_layer_count_names_both_sides(self):
        change = admin_routes._arming_change(("wangfu", 24), "wangfu", 12)
        assert change["action"] == "changed"
        assert change["re_arm_requested"] is True
        assert change["before"] == {"node_id": "wangfu", "layers": 24}
        assert change["after"] == {"node_id": "wangfu", "layers": 12}

    def test_arming_and_unarming_have_their_own_actions(self):
        armed = admin_routes._arming_change((None, None), "wangfu", None)
        assert armed["action"] == "armed" and armed["re_arm_requested"] is True
        # A node with no fixed count is Auto, #79's documented mode.
        assert armed["after"] == {"node_id": "wangfu", "layers": "auto"}
        unarmed = admin_routes._arming_change(("wangfu", 12), None, None)
        assert unarmed["action"] == "unarmed"
        assert unarmed["re_arm_requested"] is False

    def test_a_save_the_adapter_cannot_serve_is_a_drop_not_an_unarm(self):
        change = admin_routes._arming_change(
            ("wangfu", 12), None, 12, "the model's stage adapter does not serve the helper"
        )
        assert change["action"] == "dropped"
        assert change["re_arm_requested"] is False


def _failed_entry_pool():
    from omlx.engine_pool import EngineEntry, EnginePool

    pool = EnginePool()
    entry = EngineEntry(
        model_id="ling",
        model_path="/tmp/ling",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
    )
    pool._entries["ling"] = entry
    return pool


async def _save(pool, settings, request):
    manager = MagicMock()
    manager.get_settings.return_value = copy.deepcopy(settings)
    manager.set_settings.side_effect = lambda _, updated: settings.__dict__.update(
        updated.__dict__
    )
    with (
        patch("omlx.admin.routes._get_engine_pool", return_value=pool),
        patch("omlx.admin.routes._get_settings_manager", return_value=manager),
        patch("omlx.admin.routes._get_server_state", return_value=MagicMock()),
        patch.object(admin_routes, "prepare_prefill_helper"),
        patch.object(admin_routes, "release_prefill_helper"),
    ):
        return await admin_routes.update_model_settings("ling", request, is_admin=True)


class TestTheSaveResponse:
    @pytest.mark.asyncio
    async def test_re_posting_the_same_layers_reports_a_no_op(self):
        pool = _failed_entry_pool()
        settings = ModelSettings(prefill_helper_node_id="m5", prefill_helper_layers=24)
        result = await _save(
            pool, settings, admin_routes.ModelSettingsRequest(prefill_helper_layers=24)
        )
        change = result["prefill_helper_arming_change"]
        assert change["action"] == "unchanged"
        assert change["re_arm_requested"] is False

    @pytest.mark.asyncio
    async def test_a_changed_layer_count_reports_the_re_arm(self):
        pool = _failed_entry_pool()
        settings = ModelSettings(prefill_helper_node_id="m5", prefill_helper_layers=24)
        result = await _save(
            pool, settings, admin_routes.ModelSettingsRequest(prefill_helper_layers=12)
        )
        change = result["prefill_helper_arming_change"]
        assert change["action"] == "changed"
        assert change["re_arm_requested"] is True
        assert change["before"]["layers"] == 24 and change["after"]["layers"] == 12

    @pytest.mark.asyncio
    async def test_a_save_that_does_not_touch_the_helper_reports_nothing(self):
        pool = _failed_entry_pool()
        settings = ModelSettings(prefill_helper_node_id="m5", prefill_helper_layers=24)
        result = await _save(
            pool, settings, admin_routes.ModelSettingsRequest(temperature=0.3)
        )
        assert result["prefill_helper_arming_change"] is None

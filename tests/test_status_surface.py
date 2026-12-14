# SPDX-License-Identifier: Apache-2.0
"""#91: one status shape in every state.

#91: ``helper_status`` has two producers (the loaded model's manager and the
copy made before it loads) plus an unloaded fallback, and their key sets
differed -- the manager added its measured fields only while ``ready``, so a
reader that looked before a load or after a stop saw none of them. Every
state now carries the same stable keys, null where the state cannot know
them, and all four routes return them.

"""

import threading
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.admin import routes as admin_routes
from omlx.prefill_helper import routes as helper_routes
from omlx.prefill_helper.manager import FilePrep, PrefillHelperManager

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

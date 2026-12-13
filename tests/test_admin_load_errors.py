# SPDX-License-Identifier: Apache-2.0
"""Status codes returned by POST /api/models/{model_id}/load.

Loading a model used to report every failure as 500, discarding the
actionable ``EnginePoolError`` subclasses that say whether the model cannot
fit, is busy, or disappeared.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

import omlx.admin.routes as admin_routes
import omlx.server  # noqa: F401 — ensure server module is imported first
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import (
    EnginePoolError,
    HelperPrefillBusyError,
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
)


def _request(headers=None):
    """A minimal Request: the load routes read one header off it (#183)."""
    return SimpleNamespace(headers=headers or {})


class _Pool:
    def __init__(self, error):
        self._error = error

    def get_entry(self, model_id):
        entry = type("E", (), {})()
        entry.engine = None
        entry.is_loading = False
        return entry

    async def get_engine(self, model_id, allow_helper_steal=False):
        raise self._error


def _load(pool):
    originals = admin_routes._get_engine_pool
    admin_routes._get_engine_pool = lambda: pool
    try:
        return asyncio.run(admin_routes.load_model("m", _request(), is_admin=True))
    finally:
        admin_routes._get_engine_pool = originals


@pytest.mark.parametrize(
    "error, expected",
    [
        (ModelNotFoundError("m", ["a"]), 404),
        # "Cannot fit" is 507 on both load and inference (server.py maps
        # ModelTooLargeError the same way).
        (ModelTooLargeError("m", 100 << 30, 50 << 30, binding="final"), 507),
        (InsufficientMemoryError(100 << 30, 50 << 30, "need 100, have 50"), 507),
        # A load that would steal a shared prefill helper is refused with the
        # same 507 shape and a retry hint (#177).
        (
            HelperPrefillBusyError(
                "m", "aaaaaaaa", "other", request_id="r", prompt_tokens=46300
            ),
            507,
        ),
        (ModelUnavailableError("m"), 409),
        (ModelLoadingError("m"), 409),
        (ModelBusyError("m", "unload"), 409),
        # Anything else from the pool is still a server-side fault.
        (EnginePoolError("boom"), 500),
        (RuntimeError("VLM load failed"), 500),
    ],
)
def test_load_error_maps_to_status(error, expected):
    """Each EnginePoolError keeps its own status instead of a blanket 500."""
    with pytest.raises(HTTPException) as excinfo:
        _load(_Pool(error))
    assert excinfo.value.status_code == expected
    # The message carries the actionable detail; it must survive the mapping.
    assert str(excinfo.value.detail) == str(error)


def _pool_with_pending_unload():
    pool = EnginePool()
    pool._entries["m"] = EngineEntry(
        model_id="m",
        model_path="/models/m",
        model_type="embedding",
        engine_type="embedding",
        estimated_size=1024,
        engine=MagicMock(),
        pending_unload_reason="manual admin unload",
    )
    return pool


@pytest.mark.parametrize("route", ["admin", "public"])
def test_load_is_refused_while_unload_is_pending(route):
    pool = _pool_with_pending_unload()

    with pytest.raises(HTTPException) as excinfo:
        if route == "admin":
            with patch.object(admin_routes, "_get_engine_pool", lambda: pool):
                asyncio.run(admin_routes.load_model("m", _request(), is_admin=True))
        else:
            with patch.object(omlx.server._server_state, "engine_pool", pool):
                asyncio.run(omlx.server.load_model_public("m", _request(), _=True))

    assert excinfo.value.status_code == 409
    assert excinfo.value.detail == (
        "Model 'm' is busy; cannot start work while unload is pending until "
        "active requests finish or are aborted"
    )


class _RecordingPool:
    """A pool that records what the route passes to get_engine."""

    def __init__(self):
        self.calls = []

    def get_entry(self, model_id):
        entry = type("E", (), {})()
        entry.engine = None
        entry.is_loading = False
        entry.pending_unload_reason = None
        return entry

    async def get_engine(self, model_id, allow_helper_steal=False):
        self.calls.append((model_id, allow_helper_steal))


@pytest.mark.parametrize(
    "header, expected",
    [
        ("1", True),
        ("0", False),
        ("true", False),
        ("1 ", False),
        (None, False),
    ],
)
def test_the_load_routes_pass_the_override_header_through(header, expected):
    """#183: the header is the only switch, and it reaches the pool verbatim.

    Pinned at the HTTP boundary for both load routes, because the pool's own
    test cannot see whether a route reads the header at all.
    """
    headers = {} if header is None else {"x-omlx-allow-helper-steal": header}

    admin_pool = _RecordingPool()
    with patch.object(admin_routes, "_get_engine_pool", lambda: admin_pool):
        asyncio.run(
            admin_routes.load_model("m", _request(headers), is_admin=True)
        )
    assert admin_pool.calls == [("m", expected)]

    public_pool = _RecordingPool()
    with patch.object(omlx.server._server_state, "engine_pool", public_pool):
        asyncio.run(omlx.server.load_model_public("m", _request(headers), _=True))
    assert public_pool.calls == [("m", expected)]

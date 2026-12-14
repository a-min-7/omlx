# SPDX-License-Identifier: Apache-2.0
"""Tests for the #202 restart drain.

Covers the drain gate (refusal shape, what is and is not refused), the
in-flight count, the waiter that holds SIGTERM until in-flight is 0 or the
grace expires, the typed deadline abort with keep_cache, the
ServerDrainingError mapping, and the /health drain block.
"""

from __future__ import annotations

import asyncio
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx import serve_drain
from omlx.admin import routes as admin_routes
from omlx.engine_core import EngineCore, _raise_request_output_error
from omlx.exceptions import ServerDrainingError
from omlx.request import RequestOutput
from omlx.serve_drain import (
    DEFAULT_RESTART_DRAIN_GRACE_S,
    DRAIN_ERROR_CODE,
    RESTART_DRAIN_GRACE_ENV,
    RESTART_RESPAWN_ALLOWANCE_S,
    RESTART_STARTUP_FALLBACK_S,
    DrainGateMiddleware,
    drain_error_content,
    drain_grace_seconds,
    get_drain,
    is_gated_inference_request,
    reset_drain,
    retry_after_seconds,
)


@pytest.fixture(autouse=True)
def _clean_drain_state():
    reset_drain()
    yield
    reset_drain()


async def _asgi_call(app, method: str, path: str):
    """Drive a raw ASGI app once and return the sent messages."""
    sent = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 50000),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    return sent


def _status_of(sent) -> int:
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def _json_body_of(sent) -> dict:
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return json.loads(body.decode())


def _headers_of(sent) -> dict:
    start = next(m for m in sent if m["type"] == "http.response.start")
    return {k.decode().lower(): v.decode() for k, v in start["headers"]}


class TestGraceEnv:
    def test_default_is_180_seconds(self, monkeypatch):
        monkeypatch.delenv(RESTART_DRAIN_GRACE_ENV, raising=False)
        assert drain_grace_seconds() == 180.0 == DEFAULT_RESTART_DRAIN_GRACE_S

    def test_explicit_value_is_read(self, monkeypatch):
        monkeypatch.setenv(RESTART_DRAIN_GRACE_ENV, "45")
        assert drain_grace_seconds() == 45.0

    def test_zero_is_honoured_as_disable(self, monkeypatch):
        monkeypatch.setenv(RESTART_DRAIN_GRACE_ENV, "0")
        assert drain_grace_seconds() == 0.0

    @pytest.mark.parametrize("raw", ["abc", "-1", "nan", "inf"])
    def test_invalid_values_fall_back_to_the_default(self, monkeypatch, raw):
        monkeypatch.setenv(RESTART_DRAIN_GRACE_ENV, raw)
        assert drain_grace_seconds() == DEFAULT_RESTART_DRAIN_GRACE_S


class TestGatedRequestClassification:
    @pytest.mark.parametrize(
        "method,path",
        [
            ("POST", "/v1/chat/completions"),
            ("POST", "/v1/completions"),
            ("POST", "/v1/messages"),
            ("POST", "/v1/messages/count_tokens"),
            ("POST", "/v1/responses"),
            ("POST", "/v1/embeddings"),
            ("POST", "/v1/rerank"),
            ("POST", "/v1/systemone"),
            ("POST", "/v1/decisions"),
            ("POST", "/v1/audio/transcriptions"),
            ("POST", "/v1/audio/speech"),
            ("POST", "/v1/models/Qwen4/load"),
            ("POST", "/v1/models/Qwen4/unload"),
            ("POST", "/v1/web/search"),
            ("POST", "/v1/mcp/execute"),
            ("POST", "/tokenize"),
            ("POST", "/detokenize"),
            ("post", "/v1/chat/completions"),
        ],
    )
    def test_inference_posts_are_gated(self, method, path):
        assert is_gated_inference_request(method, path) is True

    @pytest.mark.parametrize(
        "method,path",
        [
            ("GET", "/v1/models"),
            ("GET", "/v1/models/status"),
            ("GET", "/v1/models/Qwen4"),
            ("GET", "/v1/audio/voices"),
            ("GET", "/health"),
            ("POST", "/health"),
            ("POST", "/api/status"),
            ("POST", "/admin/api/server/restart"),
            ("DELETE", "/v1/responses/r1"),
            ("OPTIONS", "/v1/chat/completions"),
        ],
    )
    def test_reads_admin_and_deletes_are_not_gated(self, method, path):
        assert is_gated_inference_request(method, path) is False


class TestDrainState:
    def test_begin_is_idempotent_and_keeps_the_deadline(self):
        drain = get_drain()
        first = drain.begin("restart", 30.0)
        assert first["active"] is True
        assert first["reason"] == "restart"
        assert first["phase"] == "draining"
        assert first["grace_seconds"] == 30.0
        assert first["in_flight"] == 0
        assert drain.begin("restart", 99.0) is None
        second = drain.snapshot()
        assert second["deadline_at"] == first["deadline_at"]
        assert second["grace_seconds"] == 30.0

    def test_try_enter_refuses_while_draining(self):
        drain = get_drain()
        assert drain.try_enter() is True
        drain.leave()
        drain.begin("restart", 30.0)
        assert drain.try_enter() is False
        assert drain.in_flight == 0

    def test_in_flight_never_goes_negative(self):
        drain = get_drain()
        drain.leave()
        assert drain.in_flight == 0

    def test_snapshot_shape(self):
        assert get_drain().snapshot() == {
            "active": False,
            "reason": None,
            "phase": None,
            "in_flight": 0,
            "grace_seconds": None,
            "started_at": None,
            "deadline_at": None,
        }


class TestRetryAfter:
    def test_uses_the_measured_startup(self):
        drain = get_drain()
        drain.record_startup_seconds(25.0)
        assert retry_after_seconds(drain) == int(
            math.ceil(0.0 + RESTART_RESPAWN_ALLOWANCE_S + 25.0)
        )

    def test_uses_the_named_fallback_when_startup_is_null(self):
        drain = get_drain()
        assert drain.startup_seconds is None
        assert retry_after_seconds(drain) == int(
            math.ceil(0.0 + RESTART_RESPAWN_ALLOWANCE_S + RESTART_STARTUP_FALLBACK_S)
        )

    def test_adds_the_remaining_drain_time(self):
        drain = get_drain()
        drain.record_startup_seconds(25.0)
        drain.begin("restart", 30.0)
        value = retry_after_seconds(drain)
        assert value in (70, 71)  # ceil(30 + 15 + 25), allowing 1 s of test time

    def test_is_never_zero(self):
        assert retry_after_seconds(get_drain()) >= 1


def _api_app() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    @app.get("/v1/models")
    async def models():
        return {"data": []}

    @app.get("/v1/models/status")
    async def models_status():
        return {"models": []}

    @app.post("/v1/chat/completions")
    async def chat():
        return {"id": "x"}

    @app.post("/v1/messages")
    async def messages():
        return {"id": "m"}

    @app.post("/v1/audio/transcriptions")
    async def transcribe():
        return {"text": ""}

    @app.post("/v1/web/search")
    async def web_search():
        return {"results": []}

    @app.post("/v1/mcp/execute")
    async def mcp_execute():
        return {"ok": True}

    @app.post("/tokenize")
    async def tokenize():
        return {"tokens": [1]}

    @app.post("/admin/api/server/restart")
    async def admin_restart():
        return {"ok": True}

    @app.delete("/v1/responses/{rid}")
    async def delete_response(rid: str):
        return {"deleted": rid}

    app.add_middleware(DrainGateMiddleware)
    return app


class TestDrainGate:
    def test_refuses_inference_posts_with_typed_503_and_retry_after(self):
        drain = get_drain()
        drain.record_startup_seconds(20.0)
        drain.begin("restart", 30.0)
        client = TestClient(_api_app())

        r = client.post("/v1/chat/completions")

        assert r.status_code == 503
        retry_after = int(r.headers["retry-after"])
        assert retry_after in (64, 65)  # ceil(remaining 30 + 20 + 15)
        body = r.json()
        assert body["error"]["type"] == "server_error"
        assert body["error"]["code"] == DRAIN_ERROR_CODE == "server_draining"
        assert "restarting" in body["error"]["message"]

    def test_anthropic_messages_get_the_anthropic_envelope(self):
        get_drain().begin("restart", 30.0)
        client = TestClient(_api_app())

        r = client.post("/v1/messages")

        assert r.status_code == 503
        assert "retry-after" in r.headers
        body = r.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "api_error"
        assert body["error"]["code"] == DRAIN_ERROR_CODE

    @pytest.mark.parametrize(
        "path",
        [
            "/v1/audio/transcriptions",
            "/v1/web/search",
            "/v1/mcp/execute",
            "/tokenize",
        ],
    )
    def test_other_post_endpoints_are_refused_under_the_rule(self, path):
        get_drain().begin("restart", 30.0)
        client = TestClient(_api_app())
        assert client.post(path).status_code == 503

    def test_reads_admin_and_delete_stay_answerable(self):
        get_drain().begin("restart", 30.0)
        client = TestClient(_api_app())
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").status_code == 200
        assert client.get("/v1/models/status").status_code == 200
        assert client.post("/admin/api/server/restart").status_code == 200
        assert client.delete("/v1/responses/r1").status_code == 200

    def test_idle_gate_admits_normal_requests(self):
        client = TestClient(_api_app())
        assert client.post("/v1/chat/completions").status_code == 200

    @pytest.mark.asyncio
    async def test_in_flight_counts_a_stream_until_its_generator_ends(self):
        drain = get_drain()
        first_chunk = asyncio.Event()
        release = asyncio.Event()

        async def stream_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send(
                {
                    "type": "http.response.body",
                    "body": b"data: one\n\n",
                    "more_body": True,
                }
            )
            first_chunk.set()
            await release.wait()
            await send({"type": "http.response.body", "body": b"", "more_body": False})

        app = DrainGateMiddleware(stream_app)
        task = asyncio.create_task(_asgi_call(app, "POST", "/v1/chat/completions"))
        await first_chunk.wait()
        assert drain.in_flight == 1
        release.set()
        await task
        assert drain.in_flight == 0

    @pytest.mark.asyncio
    async def test_drain_started_mid_request_refuses_the_next_and_keeps_counting_the_first(
        self,
    ):
        drain = get_drain()
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_app(scope, receive, send):
            started.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})

        app = DrainGateMiddleware(slow_app)
        first = asyncio.create_task(_asgi_call(app, "POST", "/v1/chat/completions"))
        await started.wait()
        assert drain.in_flight == 1

        snapshot = drain.begin("restart", 30.0)
        assert snapshot is not None and snapshot["in_flight"] == 1

        second = await _asgi_call(app, "POST", "/v1/chat/completions")
        assert _status_of(second) == 503
        assert _json_body_of(second)["error"]["code"] == DRAIN_ERROR_CODE
        assert drain.in_flight == 1  # a refusal is not counted

        release.set()
        await first
        assert drain.in_flight == 0


class _AbortableEngine:
    def __init__(self, drain=None, raise_exc=False):
        self.drain = drain
        self.raise_exc = raise_exc
        self.calls = []

    async def abort_all_requests(self, *, reason=None, error_code=None, keep_cache=False):
        self.calls.append(
            {"reason": reason, "error_code": error_code, "keep_cache": keep_cache}
        )
        if self.raise_exc:
            raise RuntimeError("boom")
        if self.drain is not None:
            # The client got its in-band error and the request ended.
            self.drain.leave()
        return 1


class _LegacyAbortEngine:
    """abort_all_requests from before keep_cache existed."""

    def __init__(self):
        self.calls = []

    async def abort_all_requests(self, *, reason=None, error_code=None):
        self.calls.append({"reason": reason, "error_code": error_code})
        return 1


def _pool_with(entries: dict):
    class _Pool:
        def get_loaded_model_ids(self):
            return list(entries)

        def get_entry(self, model_id):
            return entries.get(model_id)

    return _Pool()


class TestRestartRouteDrain:
    @pytest.mark.asyncio
    async def test_route_answers_202_then_waits_for_in_flight_before_sigterm(
        self, monkeypatch
    ):
        monkeypatch.setenv("OMLX_SUPERVISED", "launchd")
        monkeypatch.setenv(RESTART_DRAIN_GRACE_ENV, "30")
        drain = get_drain()
        assert drain.try_enter() is True

        with patch.object(admin_routes, "_schedule_self_terminate") as spy:
            response = await admin_routes.restart_server(is_admin=True)
            body = json.loads(response.body)

            assert response.status_code == 202
            assert body["status"] == "restarting"
            assert body["supervisor"] == "launchd"
            assert body["drain"]["active"] is True
            assert body["drain"]["in_flight"] == 1
            assert body["drain"]["grace_seconds"] == 30.0
            assert body["last_startup_seconds"] is None
            assert "expected_downtime_seconds" not in body

            waiter = drain.waiter
            assert waiter is not None
            await asyncio.sleep(0.05)
            spy.assert_not_called()  # the in-flight request still holds SIGTERM

            drain.leave()
            await waiter
            spy.assert_called_once_with(0.5)

        assert drain.in_flight == 0

    @pytest.mark.asyncio
    async def test_second_restart_request_keeps_the_first_deadline(self, monkeypatch):
        monkeypatch.setenv("OMLX_SUPERVISED", "launchd")
        monkeypatch.setenv(RESTART_DRAIN_GRACE_ENV, "30")

        drain = get_drain()
        assert drain.try_enter() is True  # holds the waiter open

        with patch.object(admin_routes, "_schedule_self_terminate"):
            first = await admin_routes.restart_server(is_admin=True)
            body_first = json.loads(first.body)
            waiter = drain.waiter
            await asyncio.sleep(0.02)
            second = await admin_routes.restart_server(is_admin=True)
            body_second = json.loads(second.body)

            assert second.status_code == 202
            assert body_second["drain"]["deadline_at"] == body_first["drain"]["deadline_at"]
            assert body_second["drain"]["grace_seconds"] == 30.0
            assert drain.waiter is waiter
            drain.leave()
            await waiter

    @pytest.mark.asyncio
    async def test_zero_grace_restores_immediate_sigterm_without_a_drain(
        self, monkeypatch
    ):
        monkeypatch.setenv("OMLX_SUPERVISED", "launchd")
        monkeypatch.setenv(RESTART_DRAIN_GRACE_ENV, "0")

        with patch.object(admin_routes, "_schedule_self_terminate") as spy:
            response = await admin_routes.restart_server(is_admin=True)

        body = json.loads(response.body)
        assert response.status_code == 202
        assert body["drain"]["active"] is False
        spy.assert_called_once_with(0.5)
        assert get_drain().active is False


class TestDrainWaiter:
    @pytest.mark.asyncio
    async def test_empty_drain_schedules_sigterm_after_the_wait_task_runs(self):
        drain = get_drain()
        drain.begin("restart", 30.0)
        with patch.object(admin_routes, "_schedule_self_terminate") as spy:
            await admin_routes._drain_then_self_terminate(30.0)
        spy.assert_called_once_with(0.5)
        assert drain.waiter is None

    @pytest.mark.asyncio
    async def test_grace_expiry_aborts_inflight_with_typed_reason_and_keep_cache(self):
        drain = get_drain()
        assert drain.try_enter() is True
        drain.begin("restart", 0.05)
        engine = _AbortableEngine(drain=drain)
        pool = _pool_with({"Qwen4": SimpleNamespace(engine=engine)})

        with (
            patch.object(admin_routes, "_get_engine_pool", lambda: pool),
            patch.object(admin_routes, "_schedule_self_terminate") as spy,
        ):
            await admin_routes._drain_then_self_terminate(0.05)

        assert len(engine.calls) == 1
        call = engine.calls[0]
        assert "restarting" in call["reason"].lower()
        assert call["error_code"] == "server_draining"
        assert call["keep_cache"] is True
        assert drain.in_flight == 0
        assert drain.snapshot()["phase"] == "aborting"
        spy.assert_called_once_with(0.5)

    @pytest.mark.asyncio
    async def test_one_failing_engine_does_not_stop_the_others(self):
        bad = _AbortableEngine(raise_exc=True)
        good = _AbortableEngine()
        pool = _pool_with(
            {
                "bad": SimpleNamespace(engine=bad),
                "good": SimpleNamespace(engine=good),
            }
        )

        with patch.object(admin_routes, "_get_engine_pool", lambda: pool):
            aborted = await admin_routes._abort_inflight_for_drain()

        assert aborted == 1
        assert len(bad.calls) == 1
        assert len(good.calls) == 1

    @pytest.mark.asyncio
    async def test_legacy_engine_signature_is_called_without_keep_cache(self):
        legacy = _LegacyAbortEngine()
        pool = _pool_with({"old": SimpleNamespace(engine=legacy)})

        with patch.object(admin_routes, "_get_engine_pool", lambda: pool):
            aborted = await admin_routes._abort_inflight_for_drain()

        assert aborted == 1
        assert legacy.calls == [
            {
                "reason": admin_routes._DRAIN_ABORT_REASON,
                "error_code": DRAIN_ERROR_CODE,
            }
        ]

    @pytest.mark.asyncio
    async def test_entry_without_abort_all_requests_is_skipped(self):
        pool = _pool_with({"x": SimpleNamespace(engine=object())})
        with patch.object(admin_routes, "_get_engine_pool", lambda: pool):
            assert await admin_routes._abort_inflight_for_drain() == 0

    @pytest.mark.asyncio
    async def test_no_pool_getter_is_not_an_error(self):
        with patch.object(admin_routes, "_get_engine_pool", None):
            assert await admin_routes._abort_inflight_for_drain() == 0


class TestServerDrainingError:
    def test_error_code_maps_to_the_typed_error(self):
        output = RequestOutput(
            request_id="r1",
            finished=True,
            finish_reason="error",
            error="oMLX is restarting: retry shortly",
            error_code=DRAIN_ERROR_CODE,
        )
        with pytest.raises(ServerDrainingError, match="restarting"):
            _raise_request_output_error(output)

    def test_other_unknown_codes_still_raise_runtime_error(self):
        output = RequestOutput(
            request_id="r1",
            finished=True,
            finish_reason="error",
            error="something else",
            error_code="not_a_drain_code",
        )
        with pytest.raises(RuntimeError) as excinfo:
            _raise_request_output_error(output)
        assert not isinstance(excinfo.value, ServerDrainingError)

    @pytest.mark.asyncio
    async def test_keep_cache_marks_the_request_for_the_snapshot_store(
        self, mock_model, mock_tokenizer
    ):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                rid = await engine.add_request(prompt="Hello")

                count = await engine.abort_all_requests(
                    reason="oMLX is restarting",
                    error_code=DRAIN_ERROR_CODE,
                    keep_cache=True,
                )

                assert count == 1
                assert rid in engine.scheduler._abort_keep_cache_ids
                output = engine._output_collectors[rid].get_nowait()
                assert output.error_code == DRAIN_ERROR_CODE
            finally:
                await engine.stop()
                engine.close()

    @pytest.mark.asyncio
    async def test_default_abort_all_requests_does_not_keep_cache(
        self, mock_model, mock_tokenizer
    ):
        with patch("omlx.engine_core.get_registry") as mock_registry:
            mock_registry.return_value.acquire.return_value = True
            engine = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                await engine.start()
                engine.scheduler.has_requests = lambda: False
                rid = await engine.add_request(prompt="Hello")

                await engine.abort_all_requests(
                    reason="oMLX is restarting", error_code=DRAIN_ERROR_CODE
                )

                assert rid not in engine.scheduler._abort_keep_cache_ids
            finally:
                await engine.stop()
                engine.close()

    def test_handler_answers_503_with_retry_after_and_code(self):
        from omlx import server as server_mod

        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat():
            raise ServerDrainingError("oMLX is restarting: retry shortly")

        @app.post("/v1/messages")
        async def messages():
            raise ServerDrainingError("oMLX is restarting: retry shortly")

        app.add_exception_handler(ServerDrainingError, server_mod.server_draining_handler)
        drain = get_drain()
        drain.record_startup_seconds(25.0)
        client = TestClient(app)

        r = client.post("/v1/chat/completions")
        assert r.status_code == 503
        assert r.headers["retry-after"] == str(int(math.ceil(25.0 + 15.0)))
        assert r.json()["error"]["code"] == DRAIN_ERROR_CODE

        r = client.post("/v1/messages")
        assert r.status_code == 503
        body = r.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "api_error"
        assert body["error"]["code"] == DRAIN_ERROR_CODE

    def test_streaming_error_payload_keeps_the_drain_code(self):
        from omlx import server as server_mod

        payload = server_mod._streaming_error_payload(
            ServerDrainingError("oMLX is restarting: retry shortly"), "chat streaming"
        )
        assert payload["error"]["code"] == DRAIN_ERROR_CODE
        assert payload["error"]["type"] == "server_error"
        assert "restarting" in payload["error"]["message"]

    def test_refusal_and_handler_share_the_same_body(self):
        assert drain_error_content("/v1/chat/completions")["error"]["code"] == DRAIN_ERROR_CODE
        anthropic = drain_error_content("/v1/messages")
        assert anthropic["type"] == "error"
        assert anthropic["error"]["code"] == DRAIN_ERROR_CODE


class TestHealthDrainBlock:
    @pytest.mark.asyncio
    async def test_health_carries_the_drain_block_idle(self):
        from fastapi import Response

        from omlx import server as server_mod

        old = server_mod._server_state.pinned_preload_complete
        try:
            server_mod._server_state.pinned_preload_complete = True
            resp = Response()
            body = await server_mod.health(resp)
        finally:
            server_mod._server_state.pinned_preload_complete = old

        assert resp.status_code == 200
        assert body["status"] == "healthy"
        assert body["drain"] == {
            "active": False,
            "reason": None,
            "phase": None,
            "in_flight": 0,
            "grace_seconds": None,
            "started_at": None,
            "deadline_at": None,
        }

    @pytest.mark.asyncio
    async def test_health_reports_an_active_drain_and_keeps_200_healthy(self):
        from fastapi import Response

        from omlx import server as server_mod

        drain = get_drain()
        assert drain.try_enter() is True
        drain.begin("restart", 30.0)
        old = server_mod._server_state.pinned_preload_complete
        try:
            server_mod._server_state.pinned_preload_complete = True
            resp = Response()
            body = await server_mod.health(resp)
        finally:
            server_mod._server_state.pinned_preload_complete = old

        assert resp.status_code == 200
        assert body["status"] == "healthy"
        block = body["drain"]
        assert block["active"] is True
        assert block["reason"] == "restart"
        assert block["phase"] == "draining"
        assert block["in_flight"] == 1
        assert block["grace_seconds"] == 30.0
        assert isinstance(block["started_at"], float)
        assert isinstance(block["deadline_at"], float)


_DRAIN_ABORT_TEXT = (
    "oMLX is restarting: this request exceeded the drain grace and was "
    "aborted; retry shortly."
)


def _fake_stream_output(**overrides):
    fields = dict(
        new_text="",
        text="",
        tokens=[],
        new_token_ids=[],
        generated_at=None,
        first_token_at=None,
        generated_until=None,
        completion_tokens=0,
        prompt_tokens=1,
        finished=False,
        finish_reason=None,
        tool_calls=None,
        logprobs=None,
        cached_tokens=0,
        error=None,
        error_code=None,
        output_text="",
        output_token_ids=[],
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _DrainingStreamEngine:
    """Yields one partial output, then raises the deadline abort error.

    That is what EngineCore.stream_outputs does on a server_draining output:
    yield it, then _raise_request_output_error.
    """

    tokenizer = None
    model_name = "test-model"
    model_type = "llama"

    async def stream_chat(self, messages=None, **kwargs):
        yield _fake_stream_output(new_text="partial")
        raise ServerDrainingError(_DRAIN_ABORT_TEXT)


class TestInBandDrainErrors:
    @pytest.mark.asyncio
    async def test_chat_sse_error_chunk_carries_the_drain_code(self):
        from omlx.api.openai_models import ChatCompletionRequest
        from omlx.server import stream_chat_completion

        messages = [{"role": "user", "content": "Hi"}]
        request = ChatCompletionRequest(
            model="test-model", messages=messages, stream=True
        )
        events = [
            event
            async for event in stream_chat_completion(
                _DrainingStreamEngine(), messages, request
            )
        ]
        assert events[-1].strip() == "data: [DONE]"
        payloads = [
            json.loads(event[len("data: "):])
            for event in events
            if event.startswith("data: {")
        ]
        assert payloads[-1]["error"]["code"] == DRAIN_ERROR_CODE
        assert payloads[-1]["error"]["type"] == "server_error"
        assert "restarting" in payloads[-1]["error"]["message"]

    @pytest.mark.asyncio
    async def test_anthropic_stream_error_event_carries_the_drain_code(self):
        from omlx.api.anthropic_models import MessagesRequest
        from omlx.server import stream_anthropic_messages

        messages = [{"role": "user", "content": "Hi"}]
        request = MessagesRequest(
            model="test-model", max_tokens=16, messages=messages, stream=True
        )
        events = [
            event
            async for event in stream_anthropic_messages(
                _DrainingStreamEngine(), messages, request
            )
        ]
        blob = "".join(events)
        assert "event: error" in blob
        error_events = [e for e in events if e.startswith("event: error")]
        assert len(error_events) == 1
        data_line = next(
            line for line in error_events[0].splitlines() if line.startswith("data: ")
        )
        payload = json.loads(data_line[len("data: "):])
        assert payload["type"] == "error"
        assert payload["error"]["type"] == "api_error"
        assert payload["error"]["code"] == DRAIN_ERROR_CODE
        assert "event: message_stop" in blob.split("event: error", 1)[1]

    @pytest.mark.asyncio
    async def test_responses_stream_failed_event_carries_the_drain_code(self):
        from omlx.api.responses_models import ResponsesRequest
        from omlx.server import stream_responses_api

        messages = [{"role": "user", "content": "Hi"}]
        request = ResponsesRequest(model="test-model", input="Hi", stream=True)
        events = [
            event
            async for event in stream_responses_api(
                _DrainingStreamEngine(), messages, request, store_response=False
            )
        ]
        failed = [e for e in events if e.startswith("event: response.failed")]
        assert failed, "".join(events)
        data_line = next(
            line for line in failed[0].splitlines() if line.startswith("data: ")
        )
        payload = json.loads(data_line[len("data: "):])
        assert payload["type"] == "response.failed"
        assert payload["response"]["error"]["code"] == DRAIN_ERROR_CODE

    @pytest.mark.asyncio
    async def test_json_keepalive_body_carries_the_drain_code_after_200_committed(
        self,
    ):
        from unittest.mock import AsyncMock

        from omlx import server as server_mod

        async def aborted():
            raise ServerDrainingError(_DRAIN_ABORT_TEXT)

        fake_request = SimpleNamespace(
            method="POST",
            url=SimpleNamespace(path="/v1/chat/completions"),
            is_disconnected=AsyncMock(return_value=False),
        )
        chunks = [
            chunk
            async for chunk in server_mod._with_json_keepalive(
                fake_request, aborted(), interval=0.01, disconnect_poll=0.01
            )
        ]
        body = json.loads("".join(chunks))
        assert body["error"]["code"] == DRAIN_ERROR_CODE
        assert body["error"]["type"] == "server_error"
        assert "restarting" in body["error"]["message"]


class TestServerWiring:
    """F1: the real app must carry the gate and the handler (#202)."""

    def test_the_real_app_wires_the_gate_outermost_and_the_handler(self):
        from omlx import server as server_mod

        classes = [getattr(m, "cls", None) for m in server_mod.app.user_middleware]
        assert DrainGateMiddleware in classes
        # add_middleware prepends, so user_middleware[0] is the outermost
        # wrapper: the gate answers before the body is read or auth runs.
        assert classes[0] is DrainGateMiddleware
        assert (
            server_mod.app.exception_handlers.get(ServerDrainingError)
            is server_mod.server_draining_handler
        )

    def test_the_real_app_answers_a_draining_inference_post_503(self):
        from omlx import server as server_mod

        get_drain().begin("restart", 30.0)
        client = TestClient(server_mod.app)
        r = client.post("/v1/chat/completions", json={})
        assert r.status_code == 503
        assert r.json()["error"]["code"] == DRAIN_ERROR_CODE
        assert "retry-after" in r.headers


class TestProcessStartClock:
    """The startup clock must start at OS process creation (#202 finding).

    At 576e21ee last_startup_seconds read 0.632 s because PROCESS_STARTED_AT
    was captured at serve_drain import, which for ``omlx serve`` happens
    after the heavy imports; the restarted process had been alive ~3.2 s
    warm / ~25.6 s cold.
    """

    def test_process_clock_uses_the_os_creation_time_not_module_import(
        self, monkeypatch
    ):
        import psutil

        # Anchored to the module-import constant, not to the clock: in a full
        # suite this test runs long after collection, so a create_time of
        # time.time() - 25 s would be later than PROCESS_STARTED_AT and the
        # last assertion would fail on elapsed time alone.
        created = serve_drain.PROCESS_STARTED_AT - 25.0
        monkeypatch.setattr(
            psutil, "Process", lambda: SimpleNamespace(create_time=lambda: created)
        )

        assert serve_drain.process_started_at() == created
        startup = serve_drain.startup_seconds_now()
        assert startup >= 25.0  # time.time() - created = since_import + 25
        # The import-time constant is later than the real process start: that
        # gap is exactly what the 0.632 s figure left out.
        assert serve_drain.PROCESS_STARTED_AT > created

    def test_process_clock_falls_back_when_creation_time_is_unavailable(
        self, monkeypatch
    ):
        import psutil

        class _NoProcess:
            def __init__(self):
                raise RuntimeError("process creation time unavailable")

        monkeypatch.setattr(psutil, "Process", _NoProcess)

        assert serve_drain.process_started_at() == serve_drain.PROCESS_STARTED_AT
        assert serve_drain.startup_seconds_now() >= 0.0

    def test_the_clock_is_not_later_than_this_module_import(self):
        assert serve_drain.process_started_at() <= serve_drain.PROCESS_STARTED_AT

# SPDX-License-Identifier: Apache-2.0
"""Graceful drain for a supervised restart (#202).

A restart requested on the admin route used to schedule SIGTERM at once, and
``timeout_graceful_shutdown`` cancelled every in-flight request 5 s later
without writing anything to the client. This module holds the process-level
drain state the restart route sets, the ASGI gate that refuses new inference
requests while it is active, and the honest numbers the admin route and
``/health`` report.

The gate is one outermost middleware so there is a single place that both
refuses and counts: an admitted inference request is counted from the moment
it enters the app until its response finishes (the ASGI call returns when the
stream generator ends, including a client disconnect), which is exactly the
set a SIGTERM would cut. Nothing else in the request path needs wiring.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any, Optional

from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

# Seconds admitted inference requests get to finish after a restart is
# requested on the admin route, before the remaining ones are aborted with a
# typed in-band error. 180 s: measured from the CCR request ledger for Qwen4
# (n=5,807 since 2026-12-13) median 59.1 s, p95 125.3 s, p99 196.2 s; 49.2% of
# requests exceed 60 s, so a 60 s grace would cut over half the requests in
# flight at the moment of a restart.
DEFAULT_RESTART_DRAIN_GRACE_S = 180.0
RESTART_DRAIN_GRACE_ENV = "OMLX_RESTART_DRAIN_GRACE_S"

# Largest supervisor respawn throttle we run: launchd ThrottleInterval 15 s on
# the host (the Mac app's auto-restart backoff is 5 s). Added to Retry-After so
# the hint covers the outage instead of sending the client back into it.
RESTART_RESPAWN_ALLOWANCE_S = 15.0

# Startup allowance used when no startup has been recorded yet — before the
# first pinned preload completes, or on a process that never runs it (no
# engine pool, a preload that does not finish). Conservative: a restart on
# the host is 38.7-41.8 s to "Server initialized" including the 15 s throttle,
# plus the pinned preload after it. Named in the 202 body's documentation so
# a caller never multiplies a null.
RESTART_STARTUP_FALLBACK_S = 60.0

# Fallback wall clock at import of this module. Only used when the OS process
# creation time is unavailable: ``omlx serve`` imports omlx.server (and this
# module) late, after the heavy imports, so this is seconds — not milliseconds
# — after the process started (it read 0.632 s where the process was 3.2 s
# old warm on the host; see process_started_at()).
PROCESS_STARTED_AT = time.time()

# The typed reason carried by every refusal and in-band abort of this drain.
DRAIN_ERROR_CODE = "server_draining"

DRAIN_REASON_RESTART = "restart"
PHASE_DRAINING = "draining"
PHASE_ABORTING = "aborting"

_ROOT_TOKENIZER_PATHS = frozenset({"/tokenize", "/detokenize"})

_DRAIN_REFUSAL_MESSAGE = (
    "oMLX is restarting and is not admitting new inference requests; "
    "retry shortly."
)


def is_gated_inference_request(method: str, path: str) -> bool:
    """True for the requests the drain refuses and counts.

    Every POST under ``/v1/`` plus the root tokenizer routes: the inference
    admission points (chat/completions, completions, messages, responses,
    embeddings, rerank, systemone, decisions, audio, models load/unload, web
    search/fetch, mcp execute) and tokenize/detokenize. Method+prefix rather
    than an enumerated list, so an endpoint added under ``/v1/`` later
    inherits the refusal instead of admitting work that SIGTERM then cuts.
    ``/health``, GET ``/v1/models*``, ``/admin/*`` and the web UI stay
    answerable.
    """
    if (method or "").upper() != "POST":
        return False
    return (
        path == "/v1"
        or path.startswith("/v1/")
        or path in _ROOT_TOKENIZER_PATHS
    )


def drain_grace_seconds() -> float:
    """Read ``OMLX_RESTART_DRAIN_GRACE_S`` (seconds); default 180.

    0 disables the drain wait (the restart self-terminates as before #202);
    a non-numeric, non-finite or negative value is logged and the default
    used. Read per request so a test or a running process can set it.
    """
    raw = os.environ.get(RESTART_DRAIN_GRACE_ENV, "").strip()
    if not raw:
        return DEFAULT_RESTART_DRAIN_GRACE_S
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Ignoring %s=%r: not a number; using %.0f s",
            RESTART_DRAIN_GRACE_ENV,
            raw,
            DEFAULT_RESTART_DRAIN_GRACE_S,
        )
        return DEFAULT_RESTART_DRAIN_GRACE_S
    if not math.isfinite(value) or value < 0:
        logger.warning(
            "Ignoring %s=%r: not a non-negative finite number; using %.0f s",
            RESTART_DRAIN_GRACE_ENV,
            raw,
            DEFAULT_RESTART_DRAIN_GRACE_S,
        )
        return DEFAULT_RESTART_DRAIN_GRACE_S
    return value


def process_started_at() -> float:
    """Wall-clock time this process was created — the base of last_startup_seconds.

    Uses psutil's ``create_time()``, the OS process start (what ``ps -o lstart``
    shows). ``PROCESS_STARTED_AT`` is only the fallback when that is
    unavailable: it is captured at import of this module, which for
    ``omlx serve`` happens seconds after the process starts (after the heavy
    imports), so measuring from it under-reported the startup — 0.632 s where
    the restarted process had been alive ~3.2 s warm / ~25.6 s cold.
    """
    try:
        import psutil

        created = float(psutil.Process().create_time())
        if math.isfinite(created) and created > 0:
            return created
    except Exception:  # noqa: BLE001 — a measurement fallback, never a failure
        logger.debug(
            "psutil process create time unavailable; using import time",
            exc_info=True,
        )
    return PROCESS_STARTED_AT


def startup_seconds_now() -> float:
    """Seconds from OS process creation to now, never negative.

    The value ``last_startup_seconds`` records when the pinned preload
    completes — the full from-process-start figure the 202 reports.
    """
    return max(0.0, time.time() - process_started_at())


class DrainState:
    """Process-wide drain state (one instance, ``get_drain()``).

    ``active`` is raised by the restart route before it answers 202 and stays
    raised until the process exits. ``in_flight`` is the count of admitted
    inference requests that have not finished; the middleware calls
    ``try_enter()`` on admission and ``leave()`` when the response ends.
    ``startup_seconds`` is the last measured time from process start to
    ``/health`` healthy — the duration after which a restarted server accepts
    work again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._reason: Optional[str] = None
        self._phase: Optional[str] = None
        self._in_flight = 0
        self._grace_seconds: Optional[float] = None
        self._started_at: Optional[float] = None
        self._deadline_at: Optional[float] = None
        self._deadline_mono: Optional[float] = None
        self._startup_seconds: Optional[float] = None
        self._waiter: Optional[object] = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    @property
    def startup_seconds(self) -> Optional[float]:
        with self._lock:
            return self._startup_seconds

    @property
    def waiter(self) -> Optional[object]:
        """The drain waiter task, or None (tests await it)."""
        with self._lock:
            return self._waiter

    def reset(self) -> None:
        """Clear all drain state — tests only."""
        with self._lock:
            self._active = False
            self._reason = None
            self._phase = None
            self._in_flight = 0
            self._grace_seconds = None
            self._started_at = None
            self._deadline_at = None
            self._deadline_mono = None
            self._startup_seconds = None
            self._waiter = None

    def begin(self, reason: str, grace_seconds: float) -> Optional[dict[str, Any]]:
        """Raise the drain flag. Returns the new snapshot, or None if already active.

        Idempotent by refusal: a second restart request while draining does not
        move the deadline and does not get a second snapshot.
        """
        with self._lock:
            if self._active:
                return None
            now = time.time()
            self._active = True
            self._reason = reason
            self._phase = PHASE_DRAINING
            self._grace_seconds = float(grace_seconds)
            self._started_at = now
            self._deadline_at = now + float(grace_seconds)
            self._deadline_mono = time.monotonic() + float(grace_seconds)
            return self._snapshot_locked()

    def try_enter(self) -> bool:
        """Admit a gated request, or False while the drain is active."""
        with self._lock:
            if self._active:
                return False
            self._in_flight += 1
            return True

    def leave(self) -> None:
        with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1

    def set_phase(self, phase: str) -> None:
        with self._lock:
            if self._active:
                self._phase = phase

    def remaining_seconds(self) -> float:
        with self._lock:
            if not self._active or self._deadline_mono is None:
                return 0.0
            return max(0.0, self._deadline_mono - time.monotonic())

    def record_startup_seconds(self, seconds: float) -> None:
        with self._lock:
            self._startup_seconds = round(float(seconds), 3)

    def startup_allowance(self) -> float:
        """The startup figure Retry-After and the dashboard use (never None)."""
        with self._lock:
            if self._startup_seconds is not None:
                return self._startup_seconds
            return RESTART_STARTUP_FALLBACK_S

    def attach_waiter(self, task: object) -> None:
        """Hold the drain waiter task so asyncio's weak reference cannot drop it."""
        with self._lock:
            self._waiter = task

    def clear_waiter(self) -> None:
        with self._lock:
            self._waiter = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "active": bool(self._active),
            "reason": self._reason,
            "phase": self._phase,
            "in_flight": int(self._in_flight),
            "grace_seconds": self._grace_seconds,
            "started_at": self._started_at,
            "deadline_at": self._deadline_at,
        }


_drain = DrainState()


def get_drain() -> DrainState:
    return _drain


def reset_drain() -> None:
    """Reset the process drain state — tests only."""
    _drain.reset()


def retry_after_seconds(state: Optional[DrainState] = None) -> int:
    """Integer seconds until the restarted process is expected to answer.

    Remaining drain + the measured startup (or RESTART_STARTUP_FALLBACK_S when
    none was recorded yet) + RESTART_RESPAWN_ALLOWANCE_S for the supervisor.
    Never 0, so it is always a valid Retry-After value.
    """
    state = state or _drain
    remaining = state.remaining_seconds()
    allowance = RESTART_RESPAWN_ALLOWANCE_S + state.startup_allowance()
    return max(1, int(math.ceil(remaining + allowance)))


def drain_error_content(
    path: str, message: str = _DRAIN_REFUSAL_MESSAGE
) -> dict[str, Any]:
    """The typed 503 body, in the API's envelope (OpenAI or Anthropic).

    Shared by the drain gate's refusal and the ServerDrainingError handler so
    a request sees one shape whether it was refused at admission or aborted
    at the deadline.
    """
    if path.startswith("/v1/messages"):
        return {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": message,
                "code": DRAIN_ERROR_CODE,
            },
        }
    return {
        "error": {
            "message": message,
            "type": "server_error",
            "param": None,
            "code": DRAIN_ERROR_CODE,
        }
    }


def drain_refusal_body(path: str) -> dict[str, Any]:
    """Body for a request refused during the drain, in its API's envelope."""
    return drain_error_content(path)


def build_drain_refusal(path: str) -> JSONResponse:
    retry_after = retry_after_seconds()
    return JSONResponse(
        status_code=503,
        content=drain_refusal_body(path),
        headers={"Retry-After": str(retry_after)},
    )


class DrainGateMiddleware:
    """Refuse new inference requests during a drain and count admitted ones.

    Added outermost so a refused request is answered before the body is read
    or any handler runs; the counted lifetime is the full ASGI call, so a
    streaming response counts until its generator ends.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if not is_gated_inference_request(scope.get("method", ""), path):
            await self.app(scope, receive, send)
            return
        drain = get_drain()
        if not drain.try_enter():
            response = build_drain_refusal(path)
            await response(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            drain.leave()

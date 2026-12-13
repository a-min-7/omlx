# SPDX-License-Identifier: Apache-2.0
"""Per-model request concurrency counters for /health (#178).

CCR sizes its admission permits from what this server actually carries, so it
needs, per model, the requests in flight right now, the peak since start, and
how many have been served. The numbers ride the engine lease the pool already
keeps: admission takes it, the streaming wrapper releases it in a ``finally``,
so an aborted or disconnected stream ends exactly when it ends. ``in_flight``
is read from ``EngineEntry.in_use`` at snapshot time; only the peak and the
served total are counters here, and neither can drift from the lease.

``requests_rejected`` (#179) is the other direction: admissions this server
refused, counted at the pool's typed refusals only (too large, insufficient
memory, busy, the #177 shared-helper gate).

``requests_overridden`` (#183) is a subset of ``requests_rejected``, not a
parallel tally: an overridden load was refused by the pool and then forced
through by an explicit caller override, so it counts in both. That keeps the
capacity signal honest — the box really was full — while letting a reader
separate "refused, nobody forced it" from "refused, an operator forced it".
 It cannot ride the lease — a
refusal never takes one — so it is its own counter, incremented where the
pool raises. Pre-pool rejections (404, 422, auth) are not counted: they never
reached admission. A refusal for a model that is not loaded creates the
entry, because "a load was refused for want of room" is exactly that case.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Iterable, Mapping


class ConcurrencyStats:
    """Peak and served totals per model, with the live count passed in.

    Thread-safe: the pool updates it from the event loop and /health reads it
    from the same loop, but the release path can run on a worker for an
    unload-pending model, so the lock is cheap insurance.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._peak: Dict[str, int] = {}
        self._served: Dict[str, int] = {}
        self._rejected: dict[str, int] = {}
        self._overridden: dict[str, int] = {}
        self.since = int(time.time())

    def acquired(self, model_id: str, in_flight: int) -> None:
        """Record a lease taken: ``in_flight`` is the model's count now."""
        with self._lock:
            if in_flight > self._peak.get(model_id, 0):
                self._peak[model_id] = int(in_flight)

    def released(self, model_id: str) -> None:
        """Record a lease released: a request has been served to its end."""
        with self._lock:
            self._served[model_id] = self._served.get(model_id, 0) + 1
            self._peak.setdefault(model_id, 0)

    def rejected(self, model_id: str) -> None:
        """Record a refused admission: the pool declined to admit this model (#179)."""
        with self._lock:
            self._rejected[model_id] = self._rejected.get(model_id, 0) + 1

    def overridden(self, model_id: str) -> None:
        """Record a refusal a caller forced through (#183).

        Always paired with ``rejected``: the decision happened, and this says
        someone overruled it.
        """
        with self._lock:
            self._overridden[model_id] = self._overridden.get(model_id, 0) + 1

    def snapshot(
        self,
        in_flight: Mapping[str, int],
        extra_model_ids: Iterable[str] = (),
    ) -> Dict[str, Any]:
        """The /health ``concurrency`` block.

        Every model that is loaded, has ever been leased, has ever been
        refused, or has a live count appears with all five integers. Counters survive an unload, so a
        model's ``requests_served`` is its total since the process started.

        ``requests_served`` counts every lease released -- completion,
        mid-stream failure, client disconnect, and the non-chat lease users
        (embeddings, rerankers, audio, benchmarks) alike. It is "requests that
        finished here", not "requests that succeeded".

        ``in_flight`` is read live from the lease count, so it can momentarily
        exceed ``peak_in_flight``: the peak advances only at acquisitions, and
        the SpecPrefill draft attach holds the model without one.

        Published unauthenticated on /health, like the loaded-model counts
        already there: anyone who can reach the port sees these ids and
        integer totals. The block describes this process only.
        """
        with self._lock:
            peak = dict(self._peak)
            served = dict(self._served)
            rejected = dict(self._rejected)
            overridden = dict(self._overridden)
        model_ids = sorted(
            set(peak)
            | set(served)
            | set(rejected)
            | set(overridden)
            | set(in_flight)
            | set(extra_model_ids)
        )
        models = {
            model_id: {
                "in_flight": int(in_flight.get(model_id, 0)),
                "peak_in_flight": int(peak.get(model_id, 0)),
                "requests_served": int(served.get(model_id, 0)),
                "requests_rejected": int(rejected.get(model_id, 0)),
                "requests_overridden": int(overridden.get(model_id, 0)),
            }
            for model_id in model_ids
        }
        return {"since": self.since, "models": models}

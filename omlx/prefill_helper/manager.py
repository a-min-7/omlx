# SPDX-License-Identifier: Apache-2.0
"""Keeps one loaded model's prefill helper running, attached and reported.

One worker thread walks the steps (find the Mac, check its oMLX and memory,
find or copy the files, start the helper, attach it) and then watches the
connection. A lost helper is detached at once and retried with backoff;
problems a retry cannot fix (version, memory, disk, pairing) wait for the
user. Model files are copied at once when 50 GB stay free, else after the
user agrees. While this Mac loads the model, the helper is copied to and
started on the other Mac, and the loaded model takes it over; nothing is
copied or started twice. The measured speeds of each model and helper Mac are kept on disk, so
a restarted helper splits its first prompt by them instead of guessing.
On Auto, a helper that runs out of GPU memory at start tries one layer fewer.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..cluster.identity import get_node_identity
from ..cluster.pairing import get_pairing_manager
from ..cluster.registry import default_devices_path
from ..exceptions import is_metal_out_of_memory
from ..oqh import format as oqh_format
from . import agent
from . import launcher as default_launcher
from .adapter import StageAdapter
from .client import HelperClient
from .launcher import UnreachableError
from .lending import forget_host
from .session import PrefillHelperSession

logger = logging.getLogger(__name__)

# Activations of one chunk and allocator headroom on a helper that does not
# say what it keeps.
_RESERVE_BYTES = 8 << 30
# The OS and other apps on a helper with unified memory; the GPU budget alone
# let the helper swap (105 GiB of layers on a 128 GB Mac or DGX Spark).
_OS_BYTES = 16 << 30
# Disk a model copy leaves free on the helper Mac without asking.
_DISK_SPARE_BYTES = 50 << 30
_RETRY_DELAYS_S = (15.0, 30.0, 60.0, 120.0, 300.0)
# A prompt that could use a helper in backoff retries it at most this often.
_RETRY_ON_USE_S = 15.0
_WATCH_S = 2.0
# Long prompts that run here while the helper is not ready log each of its
# states at most this often.
_NOTE_LOCAL_S = 60.0
# A helper with open jobs that sends nothing for this long is gone.
_STALL_S = 60.0
# A second model waits this long for a busy holder, then takes the Mac anyway:
# starving its helper forever is worse than one request falling back.
_BUSY_MAX_DEFER_S = 600.0
# A session death this soon after another model took the Mac is a displacement.
# Later than that, a dropped connection is a blip and the helper retries.
_REPLACED_WINDOW_S = 30.0
# A displaced helper re-arms only once its stop is this old AND no other model
# is holding or starting on the node. The window alone cannot bound a slow
# start — that is the _NODE_STARTS condition, and both are needed: with only
# the window, a displacer mid-start still looked "gone" to its victim, and two
# loaded models took the Mac from each other in a loop (2026-12-13, five
# cycles in three minutes, live).
_DISPLACED_SETTLE_S = 60.0
# A start that holds the node lock this long is warned about once: an
# unanswered prompt or a hung copy is otherwise visible only in a status.
_LOCK_WARN_S = 600.0
_SPEEDS_LOCK = threading.Lock()


def default_speeds_path() -> Path:
    return default_devices_path().with_name("prefill_helper_speeds.json")


class _PermanentError(Exception):
    """A problem only the user can fix; no automatic retry."""


class _CancelledError(Exception):
    """A start was interrupted: the choice changed, or the helper was stopped
    or closed while its files were being prepared."""


class _BusyHelper(Exception):
    """Another model's request holds the helper; start again when it is free.

    ``reason`` is what the status shows; ``log`` is the fuller sentence.
    """

    def __init__(self, reason: str, log: str = "") -> None:
        super().__init__(reason)
        self.log = log or reason


def transport_for(node_id: str) -> Any:
    """What drives a paired device: SSH for a Mac, the control channel for a
    helper daemon. Both modules offer the same functions."""
    try:
        key = get_pairing_manager().control_key(node_id)
    except RuntimeError:
        # No pairing manager, so no helper daemon was ever paired here.
        key = None
    return agent if key is not None else default_launcher


def helper_budget(info: dict) -> list[int]:
    """Bytes the helper may hold on each of its GPUs, from its ``remote_info``."""
    if "budgets" in info:
        # A helper daemon reports the free memory of each GPU itself. An
        # integrated GPU (DGX Spark) holds its layers in the RAM the OS needs.
        budgets = [int(b) for b in info["budgets"]]
        if info.get("integrated"):
            budgets = [min(b, int(info["memory"]) - _OS_BYTES) for b in budgets]
        return budgets
    budget = int(info["budget"])
    if info.get("memory"):
        budget = min(budget, int(info["memory"]) - _OS_BYTES)
    if info.get("available"):
        # Models the helper Mac's own server holds stay where they are; a
        # helper running there for another model makes way for this one.
        lending = info.get("lending") or {}
        freed = int(float(lending.get("active_gib") or 0) * 2**30)
        budget = min(budget, int(info["available"]) + freed)
    return [budget]


def helper_reserve(info: dict) -> int:
    """Bytes the helper keeps free on each GPU besides its layers; a helper
    daemon reports the reserve it plans its stages with."""
    reserve = info.get("reserve")
    return _RESERVE_BYTES if reserve is None else int(reserve)


def no_gpu(info: dict, name: str) -> str:
    """Why a helper daemon that answers has no GPU left."""
    error = info.get("gpu_error")
    return f"{name} lost its GPU, restart its helper" + (f": {error}" if error else "")


def copy_plan(size: int, free: int, copies: list[dict]) -> dict:
    """How to fit *size* bytes of model files on the helper Mac.

    ``copy`` leaves the spare free and runs at once. ``make_room`` first removes
    the least recently used other copies, ``low_space`` fills the disk past the
    spare; both wait for the user. ``no_space`` cannot fit without removing
    more than the other copies.
    """
    if free - size >= _DISK_SPARE_BYTES:
        return {"kind": "copy", "delete": [], "left": free - size}
    freed, delete = 0, []
    for copy in sorted(copies, key=lambda item: item["used"]):
        delete.append(copy)
        freed += copy["bytes"]
        if free + freed - size >= _DISK_SPARE_BYTES:
            return {"kind": "make_room", "delete": delete, "left": free + freed - size}
    kind = "low_space" if free >= size else "no_space"
    return {"kind": kind, "delete": [], "left": free - size}


def fit_layers(
    shared: int,
    per_layer: list[int],
    budgets: list[int],
    limit: int,
    reserve: int = _RESERVE_BYTES,
) -> int:
    """How many leading layers fit in a helper's memory, one GPU after another.

    The GPU with the most room comes first and also holds the tensors outside
    the layers; the helper places its stages the same way, on at most two GPUs.
    """
    held, layers = 0, per_layer[:limit]
    for index, budget in enumerate(sorted(budgets, reverse=True)[:2]):
        start, used = held, reserve + (shared if index == 0 else 0)
        while held < len(layers) and used + layers[held] <= budget:
            used, held = used + layers[held], held + 1
        if held == start:
            # The layers stay in order, so a GPU that holds none ends the chain.
            break
    return held


def _with_time_left(status: dict[str, Any]) -> dict[str, Any]:
    finish_at = status.pop("finish_at", None)
    if finish_at is not None and status.get("state") == "copying":
        status["seconds_left"] = max(0, round(finish_at - time.time()))
    return status


def held_layers(
    adapter: StageAdapter,
    model_path: str,
    info: dict,
    name: str,
    fixed: int | None = None,
) -> int:
    """Layers the helper holds: as many as fit, or the fixed number."""
    shared, per_layer = adapter.memory_plan(model_path)
    limit = adapter.split_limit(len(per_layer))
    budgets = helper_budget(info)
    if not budgets:
        # A helper daemon starts only with a GPU, so a lost one may come back.
        raise UnreachableError(no_gpu(info, name))
    held = fit_layers(shared, per_layer, budgets, limit, helper_reserve(info))
    if fixed is not None:
        if fixed > limit:
            raise _PermanentError(
                f"At most {limit} layers of this model can run on a helper."
            )
        if fixed > held:
            raise _PermanentError(
                f"{fixed} layers do not fit in {name}'s GPU memory; at most {held} do."
            )
        held = fixed
    if held < 1:
        raise _PermanentError(f"Not even one layer fits in {name}'s GPU memory.")
    return held


def _launch_fitting(
    launcher: Any,
    target: Any,
    model_dir: str,
    model_type: str,
    held: int,
    *,
    auto: bool,
    report: Callable[..., None],
    cancelled: Callable[[], bool],
    **launch: Any,
) -> tuple:
    """The started helper and the layers it holds.

    The file sizes leave out what loaded layers allocate besides weights.
    On Auto, a helper out of GPU memory at start tries one layer fewer.
    """
    while True:
        report("starting", layers=held)
        try:
            return launcher.launch(target, model_dir, model_type, held, **launch), held
        except launcher.LaunchError as error:
            # The error ends with the helper's last lines of stderr.
            if not auto or not is_metal_out_of_memory(error):
                raise
            if held == 1:
                raise _PermanentError(
                    f"Not even one layer fits in {target.name}'s GPU memory."
                ) from error
        logger.warning(
            "Prefill helper on %s ran out of GPU memory with %d layers; trying %d",
            target.name,
            held,
            held - 1,
        )
        if cancelled():
            raise _CancelledError("cancelled while starting the helper")
        held -= 1


def this_host() -> dict | None:
    """This Mac as the helper Mac records it, once the cluster identity exists."""
    try:
        identity = get_node_identity()
    except RuntimeError:
        return None
    return {"node_id": identity.node_id, "name": identity.friendly_name}


def release_helper(node_id: str) -> None:
    """Best effort: *node_id* drops its record that this Mac uses it as its
    helper. Only a check over SSH writes that record, so only SSH clears it."""
    host = this_host()
    if host is None or transport_for(node_id) is not default_launcher:
        return
    try:
        target = default_launcher.resolve_target(node_id)
        default_launcher.release_host(target, host["node_id"])
    except (default_launcher.LaunchError, OSError, subprocess.SubprocessError) as error:
        logger.info("Prefill helper %s keeps its host record: %s", node_id, error)


def _reach(
    launcher: Any,
    node_id: str,
    report: Callable[..., None],
    adapter: StageAdapter,
    model_path: str,
) -> tuple:
    """The helper and its ``remote_info``, if it can serve this model."""
    try:
        target = launcher.resolve_target(node_id)
    except UnreachableError:
        # Asleep, unplugged, or off the network: retried with backoff.
        raise
    except launcher.LaunchError as error:
        raise _PermanentError(str(error)) from error
    forget_host(node_id)
    report("connecting", name=target.name, link=target.link)
    info = launcher.remote_info(target, host=this_host())
    oqh = oqh_format.checkpoint_version(model_path)
    problem = launcher.incompatible(info, adapter, target.name, oqh)
    if problem is not None:
        raise _PermanentError(problem)
    if agent.searching(info):
        host = info["lending"]["host"]
        raise UnreachableError(f"busy with an oQh search for {host}")
    update = agent.outdated(info) if "contracts" in info else None
    if update:
        logger.warning("Prefill helper on %s is outdated. %s", target.name, update)
    return target, info


def _prepare_files(
    launcher: Any,
    target: Any,
    model_path: str,
    held: int,
    adapter: StageAdapter,
    report: Callable[..., None],
    ask: Callable[..., None],
    cancelled: Callable[[], bool] | None = None,
) -> str:
    """The folder on the helper Mac with the files for *held* layers.

    Missing files are copied there. ``ask`` blocks until the user agrees to
    remove other copies or fill the disk.
    """
    files = launcher.required_files(model_path, held, adapter)
    where = launcher.locate_files(target, Path(model_path).name, files)
    if where.get("found"):
        return where["found"]
    model_dir, missing = where["copy"], where["missing"]
    if not missing:
        return model_dir
    size = sum(files[name] for name in missing)
    plan = copy_plan(size, where["free"], where.get("copies", []))
    if plan["kind"] == "no_space":
        raise _PermanentError(
            f"{target.name} needs {size / 2**30:.0f} GiB free for the "
            f"model files; {where['free'] / 2**30:.0f} GiB is free."
        )
    if plan["kind"] != "copy":
        ask(
            path=model_dir,
            bytes=size,
            free=where["free"],
            prompt=plan["kind"],
            left=plan["left"],
            delete=[{"name": c["name"], "bytes": c["bytes"]} for c in plan["delete"]],
        )
    if plan["delete"]:
        launcher.delete_copies(target, [item["name"] for item in plan["delete"]])
    done, started = 0, time.time()

    def progress(name: str) -> None:
        nonlocal done
        done += files[name]
        # The average speed so far sets when the copy should end.
        finish_at = started + (time.time() - started) * size / done
        report("copying", path=model_dir, done=done, bytes=size, finish_at=finish_at)

    report("copying", path=model_dir, done=0, bytes=size)
    launcher.copy_files(
        target, model_path, model_dir, missing, progress, cancelled=cancelled
    )
    if cancelled is not None and cancelled():
        raise _CancelledError
    return model_dir


class FilePrep:
    """Copies a model's helper files before the model is loaded.

    With ``launch`` ({model_type, warm_tokens, a8_min_tokens,
    activation_fp16}) it then starts the helper, for the model being loaded
    to take over. ``check_only`` only reports whether the files are there.
    """

    def __init__(
        self,
        model_path: str,
        adapter: StageAdapter,
        node_id: str,
        layers: int | None,
        launcher: Any = None,
        after: FilePrep | None = None,
        launch: dict[str, Any] | None = None,
        check_only: bool = False,
    ):
        self.model_path, self.adapter = model_path, adapter
        self.launcher = launcher or transport_for(node_id)
        self.check_only = check_only
        self.node_id, self.layers, self._after = node_id, layers, after
        self._launch, self._sealed = launch, False
        # (target, remote_info, held layers, HelperProcess) once started.
        self.launched: tuple | None = None
        self._status: dict[str, Any] = {"state": "connecting", "node_id": node_id}
        self._ok, self._cancel = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name="omlx-prefill-helper-files", daemon=True
        )
        self._thread.start()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return _with_time_left(dict(self._status))

    def copy_files(self) -> None:
        self._ok.set()

    def cancel(self) -> None:
        self._cancel.set()
        with self._lock:
            launched, self.launched = self.launched, None
        if launched is not None:
            launched[3].stop()

    def launch_with(self, launch: dict[str, Any]) -> bool:
        """Start the helper after the files; False once that step has passed."""
        with self._lock:
            if self._sealed:
                return False
            self._launch = launch
            return True

    def adopt(
        self,
        node_id: str,
        layers: int | None,
        a8: int | None,
        activation_fp16: bool,
    ) -> tuple | None:
        """The started helper if it matches the loaded model's choice."""
        with self._lock:
            launched, self.launched = self.launched, None
            wanted = (
                self.node_id,
                self.layers,
                (self._launch or {}).get("a8_min_tokens"),
                (self._launch or {}).get("activation_fp16", False),
            )
        if launched is not None and wanted != (
            node_id,
            layers,
            a8,
            activation_fp16,
        ):
            launched[3].stop()
            return None
        return launched

    def running(self) -> bool:
        return self._thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def _set(self, state: str, **fields: Any) -> None:
        with self._lock:
            keep = {k: self._status[k] for k in ("name", "link") if k in self._status}
            # ``since`` too: the status surface promises it in every state
            # (#91), and how long a copy has been connecting is the same
            # question as how long a helper has been stopped. Stamped last,
            # as the manager does, so a field of that name would be ignored
            # rather than let the clock be forged.
            self._status = {
                "state": state,
                "node_id": self.node_id,
                **keep,
                **fields,
                "since": time.time(),
            }

    def _ask(self, **fields: Any) -> None:
        self._set("needs_files", **fields)
        while not self._ok.wait(timeout=1.0):
            if self._cancel.is_set():
                raise _CancelledError

    def _check(self, target: Any, held: int) -> None:
        files = self.launcher.required_files(self.model_path, held, self.adapter)
        where = self.launcher.locate_files(target, Path(self.model_path).name, files)
        missing = [] if where.get("found") else where["missing"]
        if missing:
            size = sum(files[name] for name in missing)
            self._set("files_missing", held=held, bytes=size, free=where["free"])
        else:
            self._set("files_ready", held=held)

    def _run(self) -> None:
        if self._after is not None:
            # Its last files may still be in flight to the same folder.
            self._after.join()
        try:
            if self._cancel.is_set():
                raise _CancelledError
            target, info = _reach(
                self.launcher, self.node_id, self._set, self.adapter, self.model_path
            )
            held = held_layers(
                self.adapter,
                self.model_path,
                info,
                target.name,
                self.layers,
            )
            if self.check_only:
                self._check(target, held)
                return
            model_dir = _prepare_files(
                self.launcher,
                target,
                self.model_path,
                held,
                self.adapter,
                self._set,
                self._ask,
                self._cancel.is_set,
            )
            with self._lock:
                launch, self._sealed = self._launch, True
            if launch is None:
                self._set("files_ready", held=held)
                return
            process, held = _launch_fitting(
                self.launcher,
                target,
                model_dir,
                launch["model_type"],
                held,
                auto=self.layers is None,
                report=self._set,
                cancelled=self._cancel.is_set,
                host_name=computer_name(),
                warm_tokens=launch["warm_tokens"],
                a8_min_tokens=launch["a8_min_tokens"],
                activation_fp16=launch["activation_fp16"],
            )
            with self._lock:
                if not self._cancel.is_set():
                    self.launched, process = (target, info, held, process), None
            if process is not None:
                process.stop()
                raise _CancelledError
        except _CancelledError:
            self._set("stopped")
        except Exception as error:  # SSH, version, memory, disk
            logger.warning("Prefill helper files not prepared: %s", error)
            self._set("error", reason=str(error))


_PREPS: dict[str, FilePrep] = {}
_PREPS_LOCK = threading.Lock()

# The session that holds each helper Mac right now. A second model's start
# waits for a holder that is running a request instead of displacing it —
# a displace drops the request to this Mac mid-prefill.
_HOLDERS: dict[str, tuple[Any, str, Any, float]] = {}
_HOLDERS_LOCK = threading.Lock()

# One start at a time per helper Mac: two launches signal each other's
# processes away, and one of them then connects to a process that is gone.
_NODE_LOCKS: dict[str, threading.Lock] = {}
_NODE_LOCKS_LOCK = threading.Lock()
# Which model is mid-start on a Mac, and since when: the waiter names it and
# its wait, so a stuck copy or an unanswered prompt is visible, not silent.
_NODE_STARTS: dict[str, tuple[str, float]] = {}
_NODE_START_WARNED: set[str] = set()


def _start_in_progress(node_id: str | None) -> str:
    """The model that is starting a helper on *node_id*, with how long."""
    if node_id is None:
        return ""
    with _NODE_LOCKS_LOCK:
        entry = _NODE_STARTS.get(node_id)
    if entry is None:
        return ""
    model, began = entry
    elapsed = time.monotonic() - began
    if elapsed >= _LOCK_WARN_S and node_id not in _NODE_START_WARNED:
        _NODE_START_WARNED.add(node_id)
        logger.warning(
            "Prefill helper start on %s has held the node for %d s; another "
            "model is waiting",
            node_id,
            int(elapsed),
        )
    return f"{model} has been starting a helper for {int(elapsed)} s"


def _node_lock(node_id: str | None) -> threading.Lock | None:
    if node_id is None:
        return None
    with _NODE_LOCKS_LOCK:
        lock = _NODE_LOCKS.get(node_id)
        if lock is None:
            lock = _NODE_LOCKS[node_id] = threading.Lock()
        return lock


def _set_holder(
    node_id: str | None,
    session: Any,
    model: str = "",
    owner: Any = None,
    since: float | None = None,
) -> None:
    if node_id is None:
        return
    with _HOLDERS_LOCK:
        if session is None:
            _HOLDERS.pop(node_id, None)
        else:
            _HOLDERS[node_id] = (
                session,
                model,
                owner,
                time.monotonic() if since is None else since,
            )


def _drop_holder(node_id: str | None, session: Any) -> None:
    if node_id is None:
        return
    with _HOLDERS_LOCK:
        entry = _HOLDERS.get(node_id)
        if entry is not None and entry[0] is session:
            _HOLDERS.pop(node_id, None)


def _holder_details(node_id: str | None) -> tuple[str, bool, float]:
    """(model, busy, age) of a live holder on *node_id*, or empty.

    A holder whose manager thread has died is no holder: nothing would ever
    poll it again, so waiting on it would mean waiting for a restart.
    """
    if node_id is None:
        return "", False, 0.0
    with _HOLDERS_LOCK:
        entry = _HOLDERS.get(node_id)
    if entry is None:
        return "", False, 0.0
    session, model, owner, since = entry
    if not getattr(session, "alive", False):
        return "", False, 0.0
    if owner is not None:
        thread = getattr(owner, "_thread", None)
        if getattr(owner, "_closed", False) or not (
            thread is not None and thread.is_alive()
        ):
            return "", False, 0.0
    return (
        model or "another model",
        bool(getattr(session, "busy", lambda: False)()),
        max(0.0, time.monotonic() - since),
    )


def _holder_model(node_id: str | None) -> str:
    """The model of a live holder on *node_id*, busy or not."""
    return _holder_details(node_id)[0]


def _busy_holder(node_id: str | None) -> str:
    """The model whose request is using *node_id*'s helper, if any."""
    model, busy, _ = _holder_details(node_id)
    return model if busy else ""


def prepare(
    model_path: str,
    adapter: StageAdapter,
    node_id: str | None,
    layers: int | None,
    *,
    restart: bool = False,
    launch: dict[str, Any] | None = None,
    check_only: bool = False,
    launcher: Any = None,
) -> None:
    """Start, keep or cancel the file copy (and with ``launch`` the helper)."""
    key = str(Path(model_path).expanduser())
    with _PREPS_LOCK:
        prep = _PREPS.pop(key, None)
        if (
            prep is not None
            and not restart
            and (prep.node_id, prep.layers) == (node_id, layers)
            and prep.status()["state"] not in ("error", "stopped")
            # A check never replaces a copy; a copy replaces a check.
            and (check_only or not prep.check_only)
            and (launch is None or prep.launch_with(launch))
        ):
            # Saving the same choice again keeps the copy going.
            _PREPS[key] = prep
            return
        if prep is not None:
            prep.cancel()
        if node_id is not None:
            _PREPS[key] = FilePrep(
                key, adapter, node_id, layers, launcher, prep, launch, check_only
            )


def file_prep(model_path: str) -> FilePrep | None:
    with _PREPS_LOCK:
        return _PREPS.get(str(Path(model_path).expanduser()))


def _take_prep(model_path: str) -> FilePrep | None:
    with _PREPS_LOCK:
        return _PREPS.pop(model_path, None)


def computer_name() -> str:
    try:
        name = subprocess.run(
            ["scutil", "--get", "ComputerName"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        name = ""
    return name or socket.gethostname()


class PrefillHelperManager:
    def __init__(
        self,
        *,
        model_path: str,
        model_type: str,
        adapter: StageAdapter,
        language_model: Any,
        attach: Callable[[PrefillHelperSession | None], None],
        chunk_tokens: int,
        launcher: Any = None,
        connect: Callable[..., HelperClient] = HelperClient,
        speeds_path: Path | None = None,
    ):
        self.model_path = str(Path(model_path).expanduser())
        # The model's A8 prefill setting, which the helper's layers follow.
        self.a8_min_tokens: int | None = None
        self.activation_fp16: bool = False
        self.speeds_path = speeds_path or default_speeds_path()
        self._saved: tuple | None = None
        self.model_type, self.adapter, self.lm = model_type, adapter, language_model
        self.attach, self.chunk_tokens = attach, chunk_tokens
        self.launcher, self.connect = launcher, connect
        self.node_id: str | None = None
        self.fixed_layers: int | None = None
        self._status: dict[str, Any] = {"state": "off"}
        self._commands: queue.Queue = queue.Queue()
        self._process = None
        self._session: PrefillHelperSession | None = None
        self._copy_ok = threading.Event()
        # Bumped only by a real stop, close or re-configure: a queued retry or
        # tick must not throw away a copy that is already running. A start
        # records the count it began with; a later bump interrupts it.
        self._abort_seq = 0
        self._abort_reason: str | None = None
        self._start_seq: int | None = None
        self._closed = False
        self._deferred_since: float | None = None
        self._took_over = False
        self._noted: dict[str, float] = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name="omlx-prefill-helper", daemon=True
        )
        self._thread.start()

    # -- commands (any thread) ------------------------------------------------

    def configure(
        self,
        node_id: str | None,
        layers: int | None,
        a8_min_tokens: int | None = None,
        activation_fp16: bool = False,
    ) -> None:
        if (node_id, layers, a8_min_tokens, activation_fp16) != (
            self.node_id,
            self.fixed_layers,
            self.a8_min_tokens,
            self.activation_fp16,
        ):
            self._abort_for("configure")
        self._commands.put(
            ("configure", node_id, layers, a8_min_tokens, activation_fp16)
        )

    def _abort_for(self, reason: str) -> None:
        """Stop a start that is in progress, naming what stopped it."""
        self._abort_reason = reason
        self._abort_seq += 1

    def _aborted(self) -> bool:
        """Whether something asked to stop since this start began."""
        return self._start_seq is not None and self._abort_seq != self._start_seq

    def copy_files(self) -> None:
        self._copy_ok.set()

    def retry(self) -> None:
        self._commands.put(("retry",))

    def retry_if_offline(self) -> None:
        """Log that a long prompt runs here, and retry a helper that is lost.

        Only when offline or displaced: any queued command cancels a copy
        waiting for the user.

        A displaced stop waits for the holder to go: this never takes the Mac
        from a live session, so a holder that stays idle indefinitely is
        resolved only by an operator — unarm it, or POST retry for this model.
        """
        with self._lock:
            status = self._status
            state, now = status["state"], time.monotonic()
            # A displaced helper is recorded "stopped", which the gate below
            # never retried: another armed model took the Mac, and this model
            # then ran every long prompt on the host until an operator POSTed
            # retry (2026-12-12 19:30 -> 2026-12-13 14:15: 2,769 requests, no
            # loop=helper row). A displacement is a loss, not a decision, so
            # it is retryable on use — but only once that model's session is
            # gone, so a live prefill is never stolen (#151).
            displaced = state == "stopped" and bool(status.get("displaced"))
            # A daemon releases an idle session, and the manager can hold the
            # dead session object while its state still reads ready/working.
            # Treat that as offline, or the scheduler treats the object as a
            # live helper and every long prompt runs here (#151).
            session = self._session
            stale = session is not None and not session.alive
            if stale:
                if state not in ("off", "stopped") or displaced:
                    # A displaced stop whose session object died under it is
                    # not terminal either: nothing would ever retry it.
                    state = "offline"
                # Two seconds after a release the watcher tears the session
                # down and says "offline" once. If this branch runs, the slot
                # survived the watcher: the session died without a teardown.
                # Name the cause here, under its own note key, so that warning
                # is not muted by the genuine-offline one (#151 review).
                if now - self._noted.get("released", float("-inf")) >= _NOTE_LOCAL_S:
                    self._noted["released"] = now
                    # The fields that separate a dead worker thread from a
                    # silently dead socket on the next occurrence: the state
                    # the stale object survived in, and whether the worker
                    # still runs (alive is constant here: not alive is the
                    # definition of stale).
                    jobs = None
                    running = None
                    try:
                        jobs = session.client.job_count()
                    except Exception:  # noqa: BLE001 - a diagnostic only
                        jobs = None
                    try:
                        running = self.running()
                    except Exception:  # noqa: BLE001 - a diagnostic only
                        running = None
                    logger.warning(
                        "Prefill helper for %s: the held session is gone "
                        "(state=%s, running=%s, jobs=%s); a retry is queued "
                        "or already pending",
                        Path(self.model_path).name,
                        status.get("state"),
                        running,
                        jobs,
                    )
            # A helper that is being detached still says ready.
            elif (
                state not in ("off", "stopped", "ready")
                and now - self._noted.get(state, float("-inf")) >= _NOTE_LOCAL_S
            ):
                self._noted[state] = now
                logger.warning(
                    "Prefill helper for %s is not ready (%s); a long prompt runs "
                    "on this Mac alone",
                    Path(self.model_path).name,
                    status.get("reason") or state,
                )
            if (
                not displaced
                and state == "offline"
                and (stale or time.time() - status["since"] >= _RETRY_ON_USE_S)
                and self._commands.empty()
            ):
                # Unlike Retry, a tick keeps the backoff growing if it fails.
                # A stale session is not a backoff: re-arm on this prompt.
                self._commands.put(("tick",))
            elif displaced and self._commands.empty():
                settled = self._displacement_settled(status)
                holder = _holder_model(self.node_id)
                note = "displaced" if settled else "displaced_held"
                if now - self._noted.get(note, float("-inf")) >= _NOTE_LOCAL_S:
                    self._noted[note] = now
                    if settled:
                        why = "re-arming on this prompt"
                    elif holder:
                        why = f"waiting for {holder} to let go"
                    else:
                        # The holder table is empty but the Mac may be
                        # mid-start: the settle window is what keeps two
                        # loaded models from taking it from each other.
                        why = "letting the Mac settle after the displacement"
                    logger.info(
                        "Prefill helper for %s: %s; %s",
                        Path(self.model_path).name,
                        status.get("reason") or "another model took this Mac",
                        why,
                    )
                if settled:
                    # Retry, not tick: a stand-down leaves the worker with
                    # wanted=False, so a tick could never start it.
                    self._commands.put(("retry",))

    def _displacement_settled(self, status: dict[str, Any]) -> bool:
        """Whether a displaced stop may be retried now.

        Three conditions, all needed: the stop itself is older than the
        settle window, no live helper holds the node, and no other model is
        mid-start on it. The last one is the correction that matters — between
        the displaced teardown and the displacer's session attaching the
        holder table is empty for the whole start, so a holder-only test
        re-armed inside that gap and two loaded models took the Mac from each
        other in a loop (2026-12-13, five cycles in three minutes, live).

        The stop's ``since`` is re-stamped by every displacement, so a helper
        that keeps losing the Mac never looks settled.
        """
        since = status.get("since")
        if not isinstance(since, (int, float)):
            # Fail closed: a status dict rebuilt by something that did not go
            # through _set is a bug, not a free node. Waiting is cheap here and
            # flapping is not (t4's F4; the #177 gate answers the same way).
            return False
        if time.time() - float(since) < _DISPLACED_SETTLE_S:
            return False
        if _holder_model(self.node_id):
            return False
        if self.node_id is not None:
            with _NODE_LOCKS_LOCK:
                entry = _NODE_STARTS.get(self.node_id)
            if entry is not None and time.monotonic() - entry[1] < _LOCK_WARN_S:
                return False
        return True

    def stop(self) -> None:
        """Stop the helper but keep the choice; Retry starts it again."""
        self._abort_for("stop")
        self._commands.put(("stop",))

    def close(self) -> None:
        self._closed = True
        self._abort_for("close")
        self._commands.put(("close",))
        self._thread.join(timeout=30)

    def session_alive(self) -> bool:
        """True while the helper session held here is actually connected.

        #79/#151: the manager's self-reported ``state`` can say ready/working
        while the session is gone. A watchdog asking "is the helper running"
        needs this fact, not that one.
        """
        with self._lock:
            session = self._session
        return bool(session is not None and session.alive)

    def displacement(self) -> dict[str, Any]:
        """Whether the helper is only stopped because another model took it.

        #151: a displaced stop is retried on use once the holder lets go,
        whereas an operator's stop stays terminal — so a watchdog must be able
        to tell the two apart. The stopped reason text cannot: a displaced
        helper and one stopped before this fix read identically.

        ``displaced`` means "waiting for a holder to let go", nothing more: a
        re-arm in flight and a failed re-arm both report False, and only a
        terminal stop needs an operator. A null ``holder`` means no holder is
        visible to THIS process (``_HOLDERS`` is per-process), which is the
        same assumption every politeness check in this file makes, not proof
        that no other model holds the node.
        """
        with self._lock:
            status = self._status
            displaced = status["state"] == "stopped" and bool(status.get("displaced"))
        if not displaced:
            return {"displaced": False, "holder": None}
        return {"displaced": True, "holder": _holder_model(self.node_id) or None}

    def live_jobs(self) -> int:
        """Helper jobs open right now, i.e. prefills running on the accelerator.

        Counts a request from the moment its job is submitted, before the first
        chunk returns — earlier than the prefill tracker sees it. The load gate
        (#177) reads this beside the tracker so a load cannot slip into the
        first-chunk window and steal the node.

        The session reference is taken under the manager lock: reading it bare
        can return None in the middle of a swap, and a mistaken zero there is
        exactly the moment the gate must not fail open. A manager that cannot
        answer raises; the gate treats an unknown count as busy.
        """
        with self._lock:
            session = self._session
        if session is None or not session.alive:
            return 0
        return session.client.job_count()

    def status(self) -> dict[str, Any]:
        """The manager's state, with the measured fields a ready session has.

        ``last_prompt.seconds`` is the session's prefill span, not the
        helper's share of it, and ``cold`` marks the session's first
        completed prompt (#86). ``helper_status`` in routes.py makes these
        keys present in every state, null where a state cannot know them, so
        a reader does not switch on the state to find them (#91).
        """
        with self._lock:
            status = _with_time_left(dict(self._status))
        session = self._session
        if session is not None and status.get("state") == "ready":
            status["layers"] = session.pick_layers()
            status["last_prompt"] = session.last_prompt
            # A prompt went past the helper's memory and ran on this Mac.
            status["out_of_memory"] = session.client.out_of_memory
            # Every reason a request fell back (memory guard, contention, a
            # protocol slip), not only the helper's own OOM.
            status["fallbacks"] = session.fallbacks()
            if session.client.job_count():
                status["state"] = "working"
        return status

    # -- worker thread ---------------------------------------------------------

    def _set(self, state: str, **fields: Any) -> None:
        with self._lock:
            keep = {k: self._status[k] for k in ("name", "link") if k in self._status}
            # node_id in every state, not only the ones that pass it (#91):
            # the status surface promises it, and "off"/"error"/"offline" used
            # to drop it, so a reader had to guard on the state to find out
            # which Mac the helper was configured for.
            self._status = {
                "state": state,
                "node_id": self.node_id,
                **keep,
                **fields,
                "since": time.time(),
            }

    def _run(self) -> None:
        attempt, wanted = 0, False
        while True:
            timeout = None
            if wanted and self._session is not None:
                timeout = _WATCH_S
            elif wanted and attempt:
                timeout = _RETRY_DELAYS_S[min(attempt - 1, len(_RETRY_DELAYS_S) - 1)]
            try:
                command = self._commands.get(timeout=timeout)
            except queue.Empty:
                command = ("tick",)
            kind = command[0]
            if kind == "close":
                self._teardown()
                return
            if kind == "configure":
                _, node_id, layers, a8, fp16 = command
                if (node_id, layers, a8, fp16) == (
                    self.node_id,
                    self.fixed_layers,
                    self.a8_min_tokens,
                    self.activation_fp16,
                ):
                    # Saving other settings must not restart a stopped helper.
                    continue
                # Speeds are saved under the helper that measured them.
                self._teardown()
                self.node_id, self.fixed_layers, self.a8_min_tokens = (
                    node_id,
                    layers,
                    a8,
                )
                self.activation_fp16 = fp16
                wanted, attempt = node_id is not None, 0
                if not wanted:
                    self._set("off")
                    continue
            elif kind == "stop":
                self._teardown()
                wanted = False
                self._set("stopped", node_id=self.node_id)
                continue
            elif kind == "retry":
                wanted, attempt = self.node_id is not None, 0
            if not wanted:
                continue
            if self._session is not None:
                client = self._session.client
                if client.stalled(_STALL_S):
                    self._session.note_failure("the helper stopped answering")
                    client.close()
                if self._session.alive:
                    self._save_speeds()
                    continue
                name = self._session.name
                stopped = self._session.client.stopped_by_helper
                replaced = self._session.client.replaced_on_helper
                reason = self._session.last_error or "the connection was lost"
                self._teardown()
                if stopped:
                    # A displacement is stood down here and decided on the
                    # prompt path (retry_if_offline), once the node has
                    # settled: re-arming from this watch would take the Mac
                    # back from the displacer inside its own start, and two
                    # loaded models would swap the helper forever (#151).
                    why = (
                        f"{name} is now helping another model"
                        if replaced
                        else f"Stopped on {name}"
                    )
                    wanted = False
                    logger.info("Prefill helper stopped: %s", why)
                    self._set(
                        "stopped",
                        node_id=self.node_id,
                        reason=why,
                        # Recorded, not parsed from the reason text: only a
                        # displacement may be retried on use later, never an
                        # operator's stop.
                        displaced=bool(replaced),
                    )
                    continue
                else:
                    other, busy, age = _holder_details(self.node_id)
                    if other and (busy or age <= _REPLACED_WINDOW_S):
                        # Another model's helper has the Mac, and it is using
                        # it or has just taken it: stand down and leave it.
                        # The polite path above says the same; this covers the
                        # connection that died mid-signal, which used to retry
                        # and take the Mac back.
                        wanted = False
                        why = f"{name} is now helping {other}"
                        logger.info("Prefill helper stopped: %s", why)
                        self._set(
                            "stopped", node_id=self.node_id, reason=why, displaced=True
                        )
                    else:
                        attempt = 1
                        self._set("offline", reason=reason)
                    continue
            try:
                self._start()
                attempt = 0
            except _BusyHelper as error:
                attempt = max(attempt, 1)
                if self._status.get("state") != "waiting":
                    logger.info("Prefill helper deferred: %s", getattr(error, "log", error))
                self._set("waiting", node_id=self.node_id, reason=str(error))
            except _CancelledError as error:
                self._set("stopped", node_id=self.node_id, reason=str(error))
                logger.info("Prefill helper start cancelled: %s", error)
            except _PermanentError as error:
                wanted = False
                self._set("error", reason=str(error))
            except Exception as error:  # network, SSH, helper crash
                logger.warning("Prefill helper did not start: %s", error)
                attempt += 1
                self._set("offline", reason=str(error))

    def _report(self, state: str, **fields: Any) -> None:
        self._set(state, node_id=self.node_id, **fields)

    def _busy_refusal(self) -> str:
        """The model holding *node_id* for a live request, if we must wait.

        Waiting is capped: past ``_BUSY_MAX_DEFER_S`` this model takes the Mac
        and the holder's in-flight requests fall back to this host, as they did
        before the hold existed. The takeover then holds for the rest of this
        start, so the check before the launch does not re-arm the clock.
        """
        if self._took_over:
            return ""
        busy = _busy_holder(self.node_id)
        if not busy:
            self._deferred_since = None
            return ""
        now = time.monotonic()
        if self._deferred_since is None:
            self._deferred_since = now
            return busy
        if now - self._deferred_since < _BUSY_MAX_DEFER_S:
            return busy
        logger.warning(
            "Taking the prefill helper from %s after %.0f s of waiting; "
            "its in-flight requests fall back to this Mac",
            busy,
            now - self._deferred_since,
        )
        self._deferred_since = None
        self._took_over = True
        return ""

    @staticmethod
    def _refuse_busy(busy: str) -> None:
        raise _BusyHelper(busy, f"another model is using the helper: {busy}")

    def _start(self) -> None:
        lock = _node_lock(self.node_id)
        if lock is not None and not lock.acquire(blocking=False):
            waiting = _start_in_progress(self.node_id)
            raise _BusyHelper(
                waiting or "another model is starting a helper on that Mac",
                "another model is already starting a helper on that Mac",
            )
        try:
            if lock is not None:
                with _NODE_LOCKS_LOCK:
                    _NODE_STARTS[self.node_id] = (
                        Path(self.model_path).name,
                        time.monotonic(),
                    )
            self._start_on_node()
        finally:
            if lock is not None:
                with _NODE_LOCKS_LOCK:
                    _NODE_STARTS.pop(self.node_id, None)
                    _NODE_START_WARNED.discard(self.node_id)
                lock.release()

    def _start_on_node(self) -> None:
        launcher = self.launcher or transport_for(self.node_id)
        self._start_seq = self._abort_seq
        self._took_over = False
        busy = self._busy_refusal()
        if busy:
            self._refuse_busy(busy)
        self._set("connecting", node_id=self.node_id)
        prep = _take_prep(self.model_path)
        adopted = None
        if prep is not None:
            self._follow(prep)
            adopted = prep.adopt(
                self.node_id,
                self.fixed_layers,
                self.a8_min_tokens,
                self.activation_fp16,
            )
        if adopted is not None:
            target, info, held, process = adopted
        else:
            target, info = _reach(
                launcher, self.node_id, self._report, self.adapter, self.model_path
            )
            held = held_layers(
                self.adapter,
                self.model_path,
                info,
                target.name,
                self.fixed_layers,
            )
            # Before the copy too: it can delete older copies and move GBs.
            busy = self._busy_refusal()
            if busy:
                self._refuse_busy(busy)
            model_dir = _prepare_files(
                launcher,
                target,
                self.model_path,
                held,
                self.adapter,
                self._report,
                self._ask,
            )
            busy = self._busy_refusal()
            if busy:
                self._refuse_busy(busy)
            process, held = _launch_fitting(
                launcher,
                target,
                model_dir,
                self.model_type,
                held,
                auto=self.fixed_layers is None,
                report=self._report,
                cancelled=self._aborted,
                host_name=computer_name(),
                warm_tokens=self.chunk_tokens,
                a8_min_tokens=self.a8_min_tokens,
                activation_fp16=self.activation_fp16,
            )
        try:
            client = self.connect(target.address, process.port, process.token)
        except Exception:
            process.stop()
            raise
        self._process = process
        # A helper daemon counts what it really loads and may hold fewer
        # layers than this Mac's estimate from the file sizes.
        held = min(held, int(client.info.get("layers") or held))
        saved = self._saved_speeds()
        self._session = PrefillHelperSession(
            client,
            self.adapter,
            self.lm,
            held,
            target.name,
            self.adapter.layer_work(self.lm),
            fixed_layers=self.fixed_layers,
            unit_helper=saved.get("helper"),
            unit_host=saved.get("host"),
            unit_extra=saved.get("extra"),
            alone_ratio=saved.get("alone"),
        )
        self._saved = tuple(saved.get(k) for k in ("helper", "host", "extra", "alone"))
        self.attach(self._session)
        _set_holder(self.node_id, self._session, Path(self.model_path).name, self)
        self._deferred_since = None
        logger.info(
            "Prefill helper ready: %s holds %d layers on %s",
            Path(self.model_path).name,
            held,
            target.name,
        )
        self._set(
            "ready",
            node_id=self.node_id,
            held=held,
            device=info.get("device"),
            memory=info.get("memory"),
            on_battery=bool(info.get("on_battery")),
        )

    def _ask(self, **fields: Any) -> None:
        # Removing other copies or filling the disk waits for the user.
        self._copy_ok.clear()
        self._report("needs_files", **fields)
        while not self._copy_ok.wait(timeout=1.0):
            if self._aborted():
                raise _CancelledError(
                    "cancelled by "
                    f"{self._abort_reason or 'stop'} while waiting to copy files"
                )

    def _follow(self, prep: FilePrep) -> None:
        """Wait for a copy started before the load; never copy alongside it."""
        if prep.node_id != self.node_id:
            prep.cancel()
            prep.join()
            return
        self._copy_ok.clear()
        while prep.running():
            status = prep.status()
            if status["state"] in ("needs_files", "copying", "starting"):
                self._set(**status)
            if self._copy_ok.is_set():
                prep.copy_files()
            if self._aborted():
                prep.cancel()
                prep.join()
                raise _CancelledError(
                    f"cancelled by {self._abort_reason or 'stop'} while copying files"
                )
            prep.join(timeout=1.0)

    def _speeds_key(self) -> str:
        # The folder name survives moving or linking the model elsewhere. A8
        # changes the helper's speed, so each setting keeps its own.
        a8 = ":a8" if self.a8_min_tokens is not None else ""
        return f"{self.node_id}:{Path(self.model_path).name}{a8}"

    def _saved_speeds(self) -> dict[str, Any]:
        data = self._load_speeds()
        if self._speeds_key() in data:
            return data[self._speeds_key()]
        # Older entries were keyed by the full model path.
        a8 = ":a8" if self.a8_min_tokens is not None else ""
        older = [
            value
            for key, value in data.items()
            if key.startswith(f"{self.node_id}:")
            and key.endswith(f"/{Path(self.model_path).name}{a8}")
        ]
        return max(older, key=lambda value: value.get("at", 0), default={})

    def _load_speeds(self) -> dict[str, Any]:
        try:
            return json.loads(self.speeds_path.read_text())
        except (OSError, ValueError):
            return {}

    def _save_speeds(self, session: Any = None) -> None:
        session = session or self._session
        if session is None:
            return
        speeds = (
            session.unit_helper,
            session.unit_host,
            session.unit_extra,
            session.alone_ratio,
        )
        if None in speeds[:2] or speeds == self._saved:
            return
        with _SPEEDS_LOCK:
            data = self._load_speeds()
            data[self._speeds_key()] = {
                "helper": speeds[0],
                "host": speeds[1],
                "extra": speeds[2],
                "alone": speeds[3],
                "at": time.time(),
            }
            try:
                self.speeds_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.speeds_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data, indent=1))
                os.replace(temporary, self.speeds_path)
            except (OSError, ValueError, TypeError) as error:
                logger.warning("Could not save prefill helper speeds: %s", error)
                return
        self._saved = speeds

    def _teardown(self) -> None:
        if self._session is not None:
            session = self._session
            self._session = None
            try:
                self.attach(None)
            finally:
                _drop_holder(self.node_id, session)
                try:
                    self._save_speeds(session)
                finally:
                    session.close()
        if self._process is not None:
            self._process.stop()
            self._process = None

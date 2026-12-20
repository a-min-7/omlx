# SPDX-License-Identifier: Apache-2.0
"""Collision comparison: fork #168 configure abort vs upstream #6524 fp16 recast.

Upstream 0.8.7 added ``activation_fp16`` to PrefillHelperManager.configure's
four-field command tuple.  Fork #168 aborts an in-progress start when a
configure changes the helper target.  The two overlap in configure() and have
two plausible resolutions for the abort check:

A. current head: the target tuple includes activation_fp16.  A configure that
   changes only the Float16 Activations recast aborts the in-progress file
   wait and starts again with the new recast.
B. fork's original check: compare only (node_id, layers, a8_min_tokens).  The
   fp16-only configure is queued without aborting the current start, so the
   running copy survives; the helper is restarted after it completes.

The same scenario runs under both: start waits at needs_files for a copy
consent, then only activation_fp16 flips to True.  The test records the start
attempts and abort reason each resolution gives.
"""

from __future__ import annotations

import time
import types

from test_prefill_helper import _FakeLauncher, _manager, _wait_state, _wait_until

from omlx.prefill_helper import manager as manager_module


def _configure_fork_original(
    manager, node_id, layers, a8_min_tokens=None, activation_fp16=False
):
    """Resolution B: the pre-rebase fork check, without fp16 in the tuple."""
    if (node_id, layers, a8_min_tokens) != (
        manager.node_id,
        manager.fixed_layers,
        manager.a8_min_tokens,
    ):
        manager._abort_for("configure")
    manager._commands.put(
        ("configure", node_id, layers, a8_min_tokens, activation_fp16)
    )


def _scenario(tmp_path, *, fp16_in_target_check):
    attached = []
    old = {"name": "Old", "bytes": 20 << 30, "used": 0.0}
    fake = _FakeLauncher(
        None, missing=["model-1.safetensors"], free=40 << 30, copies=[old]
    )
    starts = []
    reach = fake.remote_info
    fake.remote_info = lambda *args, **kwargs: (
        starts.append(1),
        reach(*args, **kwargs),
    )[1]
    manager = _manager(fake, attached, tmp_path / "speeds.json")
    if not fp16_in_target_check:
        manager.configure = types.MethodType(_configure_fork_original, manager)
    try:
        manager.configure("node-1", None)
        _wait_state(manager, "needs_files")
        initial_starts = len(starts)
        abort_seq_before = manager._abort_seq
        # Only the recast setting changes; node/layers/a8 are unchanged.
        manager.configure("node-1", None, None, True)
        if fp16_in_target_check:
            _wait_until(
                lambda: len(starts) > initial_starts,
                "the fp16 change did not restart the aborted start",
            )
            _wait_state(manager, "needs_files")
            time.sleep(0.05)
        else:
            time.sleep(1.5)
        return {
            "initial_starts": initial_starts,
            "starts_after_fp16_change": len(starts) - initial_starts,
            "state": manager.status()["state"],
            "aborted_by_change": manager._abort_seq != abort_seq_before,
        }
    finally:
        # Release the file consent so the queued configure (fork option) or
        # the restarted start (current option) finishes before close; a
        # close with a configure still queued would start the new helper and
        # wait for the 30 s join.
        manager.copy_files()
        try:
            _wait_state(manager, "ready", timeout=15)
            _wait_until(
                lambda: bool(fake.servers) and fake.servers[-1].fp16 is True,
                "the fp16 configure did not reach the helper",
                timeout=15,
            )
        finally:
            manager.close()
            manager_module._PREPS.pop(str(manager.model_path), None)


def test_fp16_recast_change_collision_between_168_and_6524(tmp_path):
    current = _scenario(tmp_path / "a", fp16_in_target_check=True)
    fork_original = _scenario(tmp_path / "b", fp16_in_target_check=False)

    assert current == {
        "initial_starts": 1,
        "starts_after_fp16_change": 1,  # aborted copy wait; start runs again
        "state": "needs_files",
        "aborted_by_change": True,
    }
    assert fork_original == {
        "initial_starts": 1,
        "starts_after_fp16_change": 0,  # copy wait survives; configure queued
        "state": "needs_files",
        "aborted_by_change": False,
    }
    assert current["starts_after_fp16_change"] == (
        fork_original["starts_after_fp16_change"] + 1
    )

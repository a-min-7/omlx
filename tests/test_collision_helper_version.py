# SPDX-License-Identifier: Apache-2.0
"""Collision comparison: upstream helper 0.1.10 floor vs fork 0.1.9 builds.

Upstream 0.8.7 bumps the CUDA helper package to 0.1.10 and raises
``agent.MIN_HELPER_VERSION`` from 0.1.9 to 0.1.10.  The fork's deployed helper-a
nodes were built from fork trees that still carried package version 0.1.9
(with the fork families qwen3_5_moe / qwen4_exp / qwen4_moe and oQh (1,2)).
The rebased tree carries upstream's 0.1.10 version and all fork family code.

Two resolutions were possible for the floor:

A. current head: keep upstream 0.1.10.  A 0.1.9 helper is accepted
   functionally (same data protocol, contracts match) but ``outdated()``
   returns a docker-pull warning, and the admin check marks version "warn".
B. keep the fork's 0.1.9 floor: a 0.1.9 helper produces no warning.

The same helper info runs through both; the test pins the exact warning /
no-warning outcome and that protocol+contracts still accept the old helper.
"""

from __future__ import annotations

from pathlib import Path

from omlx.prefill_helper import agent, wire
from omlx.prefill_helper.adapters import adapter_for

HELPER_VERSION_FILE = (
    Path(__file__).resolve().parents[1]
    / "apps/omlx-cuda-helper/omlx_cuda_helper/__init__.py"
)


def _info(version: str) -> dict:
    return {
        "version": version,
        "data_protocol": wire.PROTOCOL,
        "contracts": {
            "qwen4_exp": 1,
            "qwen4_moe": 1,
            "qwen3_5_moe": 1,
        },
        "oqh_versions": {
            "qwen4_exp": [1, 2],
            "qwen4_moe": [1, 2],
            "qwen3_5_moe": [1, 2],
        },
    }


def _observe(min_version: str, version: str):
    old = agent.MIN_HELPER_VERSION
    agent.MIN_HELPER_VERSION = min_version
    try:
        info = _info(version)
        hint = agent.outdated(info)
        return {
            "warns": hint is not None,
            "hint_mentions_floor": bool(hint and min_version in hint),
            "hint_mentions_installed": bool(hint and version in hint),
            "qwen4_moe_incompatible": agent.incompatible(
                info, adapter_for("qwen4_moe"), "helper", oqh=2
            ),
            "qwen3_5_moe_incompatible": agent.incompatible(
                info, adapter_for("qwen3_5_moe"), "helper", oqh=1
            ),
        }
    finally:
        agent.MIN_HELPER_VERSION = old


def test_helper_version_floor_collision_between_0_1_9_fork_and_0_1_10():
    # The rebased tree itself carries upstream's 0.1.10 helper release and
    # MIN_HELPER_VERSION (the existing release test pins they agree).
    assert '__version__ = "0.1.10"' in HELPER_VERSION_FILE.read_text()
    assert agent.MIN_HELPER_VERSION == "0.1.10"

    current_019 = _observe("0.1.10", "0.1.9")
    alternative_019 = _observe("0.1.9", "0.1.9")
    current_0110 = _observe("0.1.10", "0.1.10")

    # Resolution A (current): version 0.1.9 warns, but both fork families are
    # still accepted by the wire contract check (same protocol + contract).
    assert current_019 == {
        "warns": True,
        "hint_mentions_floor": True,
        "hint_mentions_installed": True,
        "qwen4_moe_incompatible": None,
        "qwen3_5_moe_incompatible": None,
    }
    # Resolution B (fork 0.1.9 floor): no warning for the deployed 0.1.9.
    assert alternative_019 == {
        "warns": False,
        "hint_mentions_floor": False,
        "hint_mentions_installed": False,
        "qwen4_moe_incompatible": None,
        "qwen3_5_moe_incompatible": None,
    }
    # A rebuilt 0.1.10 helper passes in every resolution.
    assert current_0110["warns"] is False
    assert current_0110["qwen4_moe_incompatible"] is None
    assert current_0110["qwen3_5_moe_incompatible"] is None

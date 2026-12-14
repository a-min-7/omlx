# SPDX-License-Identifier: Apache-2.0
"""#84: the layer fit is a capacity answer, not a target.

Arming to the gate's maximum measured ~40 % slower than a moderate split on
one model, one prompt length and one helper node. The figure stays, but it
says what it is: a ceiling with its provenance, and no recommendation —
because the k~24 optimum is not a property of the split, and baking it in
would repeat the #152 mistake in a different currency.
"""

import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import omlx
from omlx.prefill_helper import routes as helper_routes

OMLX = Path(omlx.__file__).parent


class TestTheFigureSaysWhatItIs:
    def test_a_capacity_with_its_provenance(self):
        detail = helper_routes._layers_fit_detail(
            {"budgets": [1 << 30], "memory": 2 << 30, "available": 3 << 30, "reserve": 4},
            [1 << 30],
        )
        assert detail["kind"] == "capacity"
        assert detail["recommended_layers"] is None
        # measured_at parses as an ISO timestamp with an offset: the figure is
        # read from the helper's report at a moment, not benchmarked.
        assert datetime.fromisoformat(detail["measured_at"]).tzinfo is not None
        inputs = detail["inputs"]
        assert inputs["available_bytes"] == 3 << 30
        assert inputs["memory_bytes"] == 2 << 30
        assert inputs["budgets_bytes"] == [1 << 30]
        assert inputs["reserve_bytes"] == 4
        assert inputs["source"] == "helper-daemon"

    def test_a_paired_host_report_names_its_own_source(self):
        detail = helper_routes._layers_fit_detail(
            {"budget": 1 << 30, "available": 2 << 30}, [1 << 30]
        )
        assert detail["inputs"]["source"] == "paired-host"
        assert detail["recommended_layers"] is None

    def test_the_deprecated_key_and_the_new_one_agree(self, monkeypatch):
        class Transport:
            def resolve_target(self, node_id):
                return SimpleNamespace(link="tb", name="studio", address="x")

            def remote_info(self, target):
                return {"budgets": [64 << 30], "memory": 128 << 30, "device": "gb10"}

            def incompatible(self, info, adapter, name, version):
                return None

        class Adapter:
            def memory_plan(self, path):
                return (100, [10] * 8)

            def split_limit(self, layers):
                return layers

        monkeypatch.setattr(helper_routes, "transport_for", lambda node: Transport())
        row = helper_routes._candidate(
            {"node_id": "studio", "friendly_name": "Studio", "caps": {}},
            "/models/m",
            Adapter(),
        )
        assert row["max_layers_fit"] == row["layers_fit"] == 8
        assert row["layers_fit_detail"]["kind"] == "capacity"
        assert row["layers_fit_detail"]["recommended_layers"] is None


class TestNoRecommendationEverAppears:
    def test_no_code_path_sets_recommended_layers_to_a_number(self):
        # The point of it being null is that a later "just default it to 24"
        # has to fail here. Every assignment or dict entry must be None.
        pattern = re.compile(r'recommended_layers["\']?\s*[:=]\s*(\S+)')
        offenders = []
        for path in OMLX.rglob("*.py"):
            for number, line in enumerate(path.read_text().splitlines(), 1):
                for match in pattern.finditer(line):
                    value = match.group(1)
                    if not value.startswith(("None", "null")):
                        offenders.append(f"{path.relative_to(OMLX)}:{number}: {line.strip()}")
        assert offenders == []

    def test_the_documented_provenance_shape_is_named(self):
        # A recommendation without provenance is a guess wearing a number, so
        # the shape it must carry is written where the field is created.
        docstring = helper_routes._candidate.__doc__ or ""
        for field in (
            "model fingerprint",
            "helper node",
            "warm mean",
            "measured_at",
            "oMLX version",
            "helper commit",
        ):
            assert field in docstring, f"{field!r} missing from _candidate's docstring"

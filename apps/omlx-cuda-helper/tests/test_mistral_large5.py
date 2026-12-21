# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 / NemoChonk stages must reproduce the oMLX contract fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from omlx_cuda_helper import families  # noqa: E402
from omlx_cuda_helper.families import mistral_large5  # noqa: E402
from omlx_cuda_helper.families.mistral_large5.stage import load_stage  # noqa: E402

# Recorded by tests/fixtures/record_prefill_contract.py in the oMLX tree.
FIXTURE = Path(__file__).parents[3] / "tests/fixtures/prefill_contract/mistral_large5"
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(), reason="the oMLX contract fixture is not next to this tree"
)


def _case():
    meta = json.loads((FIXTURE / "meta.json").read_text())
    data = np.load(FIXTURE / "case.npz")
    arrays = {name: (data[name], dtype) for name, dtype, _, _ in meta["manifest"]}
    return meta, arrays


def _group(arrays, tag):
    return {n[len(tag) :]: v for n, v in arrays.items() if n.startswith(tag)}


def _replay(bounds):
    meta, arrays = _case()
    k, sizes, skip = meta["layers"], meta["sizes"], meta["prefix_chunks"]
    assert meta["contract"] == mistral_large5.CONTRACT
    assert all(a >= mistral_large5.FIRST_STAGE_MIN for a in bounds[1:-1])
    stages = [
        load_stage(FIXTURE / "model", first, last)
        for first, last in zip(bounds, bounds[1:])
    ]
    for stage in stages:
        stage.drop_layer()
        stage.add_layer()
    jobs = [stage.new_job(min(stage.last, k) - stage.first) for stage in stages]
    for stage, job in zip(stages, jobs):
        stage.enable_kernels()
        stage.load_prefix(job, _group(arrays, "p:"))
    tokens = np.asarray(meta["ids"], dtype=np.int32)[sum(sizes[:skip]) :]
    start = 0
    for index, size in enumerate(sizes[skip:]):
        boundary, state = {}, {}
        for stage, job in zip(stages, jobs):
            boundary, own = stage.run(
                job,
                start=start,
                tokens=tokens[start : start + size],
                boundary=boundary or None,
                inputs=_group(arrays, f"in{index}:"),
                following=0,
                capture=None,
            )
            assert all(
                stage.first <= int(name.split(".")[0]) < stage.last for name in own
            )
            state.update(own)
        start += size
        yield index, boundary, state


@pytest.mark.parametrize(
    "bounds",
    [(0, 3), (0, 1, 3), (0, 2, 3), (0, 5)],
    ids=["one-stage", "cut-1", "cut-2", "more-held-than-used"],
)
def test_stages_reproduce_the_contract_fixture(bounds):
    meta, arrays = _case()
    for index, boundary, state in _replay(bounds):
        for tag, got in ((f"b{index}:", boundary), (f"s{index}:", state)):
            want = _group(arrays, tag)
            assert sorted(got) == sorted(want), tag
            for name, (data, dtype) in got.items():
                expected, expected_dtype = want[name]
                assert (dtype, data.dtype, data.shape) == (
                    expected_dtype,
                    expected.dtype,
                    expected.shape,
                ), tag + name
                if data.dtype.kind == "f":
                    np.testing.assert_allclose(
                        data,
                        expected,
                        rtol=meta["rtol"],
                        atol=meta["atol"],
                        err_msg=tag + name,
                    )
                else:
                    np.testing.assert_array_equal(data, expected, err_msg=tag + name)


@pytest.mark.parametrize("cut", [2, 3, 4])
def test_two_stages_match_one_stage(cut):
    meta, _ = _case()
    ids = np.asarray(meta["ids"], dtype=np.int32)
    sizes = meta["sizes"]
    chunks = []
    start = 0
    for size in sizes:
        chunks.append(ids[start : start + size])
        start += size

    def run(bounds):
        stages = [
            load_stage(FIXTURE / "model", first, last)
            for first, last in zip(bounds, bounds[1:])
        ]
        jobs = [stage.new_job(stage.last - stage.first) for stage in stages]
        for tokens in chunks:
            boundary = None
            state = {}
            for stage, job in zip(stages, jobs):
                boundary, own = stage.run(
                    job,
                    start=0,
                    tokens=tokens,
                    boundary=boundary,
                    inputs={},
                    following=0,
                    capture=None,
                )
                state.update(own)
        return boundary, state

    whole_boundary, whole_state = run((0, 5))
    split_boundary, split_state = run((0, cut, 5))
    assert sorted(split_boundary) == sorted(whole_boundary)
    for name, got in split_boundary.items():
        np.testing.assert_array_equal(got[0], whole_boundary[name][0], err_msg=name)
    assert sorted(split_state) == sorted(whole_state)
    for name, got in split_state.items():
        np.testing.assert_array_equal(got[0], whole_state[name][0], err_msg=name)


def test_plan_counts_only_what_a_stage_loads():
    meta, _ = _case()
    stored = mx.load(str(FIXTURE / "model" / "model.safetensors"))
    shared, layers = mistral_large5.plan(FIXTURE / "model")
    assert families.contracts()["mistral_large5"] == mistral_large5.CONTRACT
    assert len(layers) == meta["model_layers"]
    assert shared == stored["language_model.model.embed_tokens.weight"].nbytes
    prefix = "language_model.model.layers."
    for index, size in enumerate(layers):
        expected = sum(
            value.nbytes
            for name, value in stored.items()
            if name.startswith(f"{prefix}{index}.")
        )
        assert size == expected
    assert not mistral_large5.resident("language_model.lm_head.weight")
    assert not mistral_large5.resident("language_model.model.norm.weight")
    assert not mistral_large5.resident(
        "language_model.model.wide_residual_readout.read_logit"
    )
    assert not mistral_large5.resident("language_model.mtp.layers.0.x")


def test_layer_specs_parse_the_nemochonk_pattern():
    text = {
        "hybrid_layer_pattern": (
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        ),
        "index_topk": 2048,
    }
    specs = mistral_large5.layer_specs(text)
    assert len(specs) == 40
    assert sum(spec[0] == "full_attention" for spec in specs) == 8
    assert sum(spec[1] == "moe" for spec in specs) == 28
    assert sum(spec[1] == "dense" for spec in specs) == 4
    assert sum(spec[1] == "none" for spec in specs) == 8
    assert all(spec[2] and spec[3] for spec in specs if spec[0] == "full_attention")


def test_plan_adds_only_the_dense_growth_of_two_dimensional_linears(tmp_path):
    layer = "language_model.model.layers.0"
    arrays = {
        f"{layer}.self_attn.wqkv_gate.weight": mx.zeros((16, 8), mx.uint32),
        f"{layer}.self_attn.wqkv_gate.scales": mx.zeros((16, 2), mx.bfloat16),
        f"{layer}.self_attn.wqkv_gate.biases": mx.zeros((16, 2), mx.bfloat16),
        f"{layer}.mlp.switch_mlp.w1.weight": mx.zeros((4, 8, 8), mx.uint32),
        f"{layer}.mlp.switch_mlp.w1.scales": mx.zeros((4, 8, 2), mx.uint8),
        "language_model.model.embed_tokens.weight": mx.zeros((4, 8), mx.bfloat16),
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), arrays)
    config = {
        "model_type": "mistral_large5",
        "text_config": {"num_hidden_layers": 1},
        "quantization": {
            "group_size": 32,
            "bits": 4,
            "mode": "affine",
            f"{layer}.mlp.switch_mlp.w1": {
                "group_size": 32,
                "bits": 4,
                "mode": "mxfp4",
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    shared, layers = mistral_large5.plan(tmp_path)
    stored = sum(a.nbytes for a in arrays.values())
    embed = arrays["language_model.model.embed_tokens.weight"].nbytes
    assert shared == embed
    dense_linear = 16 * 64 * 2
    packed_linear = sum(
        a.nbytes
        for name, a in arrays.items()
        if "wqkv_gate" in name
    )
    assert layers[0] == stored - embed + dense_linear - packed_linear

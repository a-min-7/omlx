# SPDX-License-Identifier: Apache-2.0
"""Low-peak-memory checkpoint loader for Mistral Large 5 (NemoChonk)."""

import json
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ..deepseek_v41.loading import _load_shard
from ..mlx_lm_mtp import get_mtp_depth, is_mtp_active, is_mtp_depth_fixed
from .config import ModelConfig
from .model import Model
from .processing import load_processor

logger = logging.getLogger(__name__)


def _quantize_model_for_weights(
    model: nn.Module, weights: dict[str, mx.array], config: ModelConfig
) -> None:
    quantization = config.quantization
    if quantization is None:
        return
    default_spec = {
        k: quantization[k] for k in ("group_size", "bits", "mode") if k in quantization
    }

    def predicate(path: str, _module: nn.Module) -> bool | dict[str, Any]:
        if f"{path}.scales" not in weights:
            return False
        return quantization.get(path, default_spec)

    nn.quantize(model, class_predicate=predicate)


_VISION_WEIGHT_PREFIXES = ("vision_tower.", "multi_modal_projector.")


def load(
    path: str | Path,
    *,
    trust_remote_code: bool = False,
    lazy: bool = False,
    load_mtp: bool = False,
    load_vision: bool = True,
    keep_layers: int | None = None,
    with_processor: bool = True,
    **kwargs: Any,
) -> tuple[Model, Any]:
    """Load a converted Mistral Large 5 MLX checkpoint and its processor.

    ``keep_layers`` keeps only the first layers (and the tensors a prefill
    helper needs); ``with_processor`` skips the tokenizer and image processor.
    """
    del kwargs
    model_path = Path(path)
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(raw_config)
    if not load_vision:
        config.vision_config = None

    model = Model(config)
    if keep_layers is not None:
        # A prefill helper holds the embedding and the first layers only; the
        # head, final norm/readout and MTP module stay on the host and their
        # weight files may not have been copied to the helper Mac.
        lm = model.language_model
        lm.model.layers = lm.model.layers[:keep_layers]
        for name in ("lm_head", "mtp"):
            if name in lm:
                del lm[name]
        for name in ("norm", "wide_residual_readout"):
            if name in lm.model:
                del lm.model[name]

    shards = sorted(model_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {model_path}")

    mtp_requested = bool(load_mtp or is_mtp_active())
    skipped = () if load_vision else _VISION_WEIGHT_PREFIXES
    if not mtp_requested:
        skipped += ("language_model.mtp.",)
    weights: dict[str, mx.array] = {}
    has_mtp_weights = False
    for shard in shards:
        values = mx.load(str(shard)) if lazy else _load_shard(shard, skipped)
        for key, value in values.items():
            if key.startswith("language_model.mtp."):
                if mtp_requested:
                    has_mtp_weights = True
                    weights[key] = value
                continue
            if not load_vision and key.startswith(_VISION_WEIGHT_PREFIXES):
                continue
            weights[key] = value

    if mtp_requested and has_mtp_weights:
        model.language_model.attach_mtp()

    weights = model.sanitize(weights)
    if keep_layers is not None:
        # A helper holds only the first layers; the checkpoint files also carry
        # the rest of the model. Quantized weights keep their metadata parts.
        kept = {name for name, _ in tree_flatten(model.parameters())}
        stems = {name.removesuffix(".weight") for name in kept}
        weights = {
            name: value
            for name, value in weights.items()
            if name in kept
            or (
                name.rsplit(".", 1)[-1] in ("scales", "biases")
                and name.rsplit(".", 1)[0] in stems
            )
        }
    _quantize_model_for_weights(model, weights, config)
    model.load_weights(list(weights.items()), strict=True)
    if not lazy:
        mx.eval(model.parameters())
    model.eval()
    model.language_model.configure_mtp(
        mtp_requested and has_mtp_weights,
        get_mtp_depth(),
        depth_fixed=is_mtp_depth_fixed(),
    )

    processor = (
        load_processor(model_path, trust_remote_code=trust_remote_code)
        if with_processor
        else None
    )
    return model, processor

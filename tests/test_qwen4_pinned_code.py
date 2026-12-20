# SPDX-License-Identifier: Apache-2.0
"""#6738 regression check: Qwen4 tokenizer/processor files are sha256-pinned.

Upstream 0.8.7 loads Qwen4 tokenizer/processor code through
``omlx.patches.trusted_remote_code`` without requiring Trust Remote Code
when every file's bytes match a pinned sha256. The four files hashed from
the host's Qwen4-35B-A3B-oQ4e-mtp checkpoint are all pinned:

* tokenization_qwen4.py  ce4252e2...
* encoding_qwen4.py      65b904c1...
* processing_qwen4.py    8dc71255...
* qwen4_detector.py      c2d6667e...

The existing generic loading test in test_model_loading.py covers pinned
tokenizer/processor code without trust; this file pins the Qwen4 hashes and
the multi-file relative-import case (tokenization_qwen4/processing_qwen4
import .encoding_qwen4, qwen4_detector) that the model's auto_map needs.
"""

from __future__ import annotations

import hashlib

import pytest
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer

from omlx.patches.trusted_remote_code import TRUSTED_REMOTE_CODE
from omlx.utils import model_loading as _model_loading  # installs the pin patch

QWEN4_PINS = {
    "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18": (
        "Qwen/Qwen4-35B-A3B@e4636e21/tokenization_qwen4.py"
    ),
    "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7": (
        "Qwen/Qwen4-35B-A3B@66faf226/encoding_qwen4.py"
    ),
    "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/processing_qwen4.py"
    ),
    "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/qwen4_detector.py"
    ),
}


def test_qwen4_tokenizer_and_processor_files_are_pinned():
    for digest, expected in QWEN4_PINS.items():
        assert TRUSTED_REMOTE_CODE.get(digest) == expected


def _write_tokenizer_checkpoint(tmp_path, *, pin_helper: bool):
    helper_code = b"VALUE = 7\n"
    main_code = (
        b"from transformers import PreTrainedTokenizerFast\n"
        b"from .encoding_qwen4 import VALUE\n"
        b"class T(PreTrainedTokenizerFast):\n"
        b"    value = VALUE\n"
        b"    def grammar(self):\n"
        b"        import omlx_absent_module\n"
    )
    (tmp_path / "encoding_qwen4.py").write_bytes(helper_code)
    (tmp_path / "tokenization_qwen4.py").write_bytes(main_code)
    Tokenizer(models.WordLevel({"a": 0}, unk_token="a")).save(
        str(tmp_path / "tokenizer.json")
    )
    (tmp_path / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "T", "auto_map": '
        '{"AutoTokenizer": [null, "tokenization_qwen4.T"]}}'
    )
    return hashlib.sha256(main_code).hexdigest(), hashlib.sha256(
        helper_code
    ).hexdigest(), pin_helper


def test_pinned_qwen4_style_relative_import_loads_without_trust(tmp_path, monkeypatch):
    main_hash, helper_hash, _ = _write_tokenizer_checkpoint(
        tmp_path, pin_helper=True
    )
    monkeypatch.setitem(TRUSTED_REMOTE_CODE, main_hash, "")
    monkeypatch.setitem(TRUSTED_REMOTE_CODE, helper_hash, "")

    tokenizer = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)

    assert type(tokenizer).__name__ == "T"
    assert tokenizer.value == 7


def test_unpinned_relative_import_is_refused(tmp_path, monkeypatch):
    main_hash, _, _ = _write_tokenizer_checkpoint(tmp_path, pin_helper=False)
    monkeypatch.setitem(TRUSTED_REMOTE_CODE, main_hash, "")
    # helper_pinned.py is deliberately not in the pinned set.

    with pytest.raises(ValueError, match="oMLX has not pinned"):
        AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)

# SPDX-License-Identifier: Apache-2.0
"""#84: the layer fit reads as a capacity, not a recommendation.

The server side is pinned in tests/test_prefill_fit_capacity.py. This file
pins the half that misled the operator: the picker suffix said "N layers fit"
as though it were an allowance to take, and the selector's last option was
the gate's ceiling with nothing saying what it meant.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "omlx_web" / "templates"
I18N = ROOT / "omlx_web" / "i18n"
MODAL = TEMPLATES / "dashboard" / "_modal_model_settings.html"


def _locale(name: str) -> dict:
    return json.loads((I18N / f"{name}.json").read_text(encoding="utf-8"))


class TestTheWording:
    def test_the_fit_suffix_says_at_most(self):
        # "N layers fit" is true and reads as a target. "at most" is the
        # ceiling the number actually is.
        key = "modal.model_settings.prefill_helper_fits"
        assert "at most" in _locale("en")[key]
        assert "höchstens" in _locale("de")[key]
        # t4 F1: the qualifier must reach every locale, not only the two that
        # were translated. Untranslated locales carry the English sentence,
        # which is this file's convention for a changed key.
        qualifiers = ("at most", "höchstens", "al massimo", "最多")
        for path in sorted(I18N.glob("*.json")):
            value = _locale(path.stem)[key]
            assert any(q in value for q in qualifiers), (path.name, value)

    def test_the_capacity_note_says_ceiling_and_costs_nothing_numeric(self):
        note = _locale("en")["modal.model_settings.prefill_helper_capacity_note"]
        assert "ceiling" in note and "not a target" in note
        # No number: the k~24 optimum is one model on one prompt length, and a
        # number here would be wrong on the next model (#84, #152).
        assert not any(character.isdigit() for character in note)

    def test_the_note_is_rendered_under_the_layer_selector(self):
        html = MODAL.read_text(encoding="utf-8")
        assert "prefill_helper_capacity_note" in html
        # It sits with the layer selector, not on some unrelated panel.
        selector = html.index("prefill_helper_layers")
        note = html.index("prefill_helper_capacity_note")
        assert 0 < note - selector < 2000

    def test_every_locale_carries_the_note(self):
        # The key sets must stay identical (the loader merges over en, and
        # test_mcp_expose_tools_ui checks parity); a locale without a
        # translation carries the English sentence, which is the convention
        # this file already follows for new keys.
        key = "modal.model_settings.prefill_helper_capacity_note"
        en = _locale("en")[key]
        for path in sorted(I18N.glob("*.json")):
            locale = _locale(path.stem)
            assert key in locale, path.name
            assert locale[key].strip(), path.name
        assert "ceiling" in en

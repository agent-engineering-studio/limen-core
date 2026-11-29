"""The numbers of a text against its facts: IdroGEO and rain.

The IdroGEO cases moved from Limen (tests/unit/test_affidabilita_iffi.py).
"""

from __future__ import annotations

import ispra_idrogeo.grounding as library
import pytest

from limen_core.idrogeo_grounding import (
    LIMEN_RULES,
    Misquote,
    misattributed_numbers,
    source_of,
    unsupported_numbers,
)
from limen_core.rain_grounding import check_rain_text


def test_the_source_of_an_idrogeo_answer() -> None:
    assert source_of({"source": " ISPRA IFFI, CC BY-SA 4.0 "}) == "ISPRA IFFI, CC BY-SA 4.0"
    assert source_of({"source": 3, "idrogeo_source": "ISPRA PIR"}) == "ISPRA PIR"
    assert source_of({"source": "  "}) is None
    assert source_of({}) is None


def test_numbers_not_found_in_the_facts() -> None:
    assert unsupported_numbers("Bari ha 9 frane.", {"frane": 9}) == []
    assert unsupported_numbers("Bari ha 53 frane.", {"frane": 9}) == ["53"]
    assert unsupported_numbers("Caddero 40 mm.", {"frane": 9}, "pioggia 40 mm") == []


def test_a_true_number_said_of_the_wrong_thing() -> None:
    # 4,038 is in the facts, but it is the landslides dated to the day.
    facts = {"frane": 12000, "frane_al_giorno": 4038}
    text = "In Puglia IFFI censisce 4.038 frane."
    assert unsupported_numbers(text, facts) == []
    [m] = misattributed_numbers(text, facts)
    assert isinstance(m, Misquote)
    assert (m.said, m.key, m.fact) == ("4.038", "frane", 12000.0)
    assert misattributed_numbers("In Puglia IFFI censisce 12.000 frane.", facts) == []
    assert misattributed_numbers("Ne sono datate al giorno 4.038 frane.", facts) == []


def test_limen_rules_go_before_the_library_s() -> None:
    assert [r.key for r in LIMEN_RULES] == ["frane_al_giorno", "frane"]
    assert Misquote is library.Misquote


def test_rain_numbers_against_the_rain_facts() -> None:
    facts = [
        {
            "cumulated_mm": 180,
            "duration_h": 35,
            "intensity_mm_h": 5.1,
            "threshold_intensity_mm_h": 0.9,
        }
    ]
    assert check_rain_text("In 35 ore sono caduti 180 mm, 5.1 mm/h.", facts) == []
    [invented] = check_rain_text("Sono caduti 250 mm.", facts)
    assert (invented.text, invented.unit, invented.fault) == ("250 mm", "mm", "invented")
    [unit] = check_rain_text("La soglia era 180 mm/h.", facts)
    assert unit.fault == "unit"
    # A number in the question is not checked.
    assert check_rain_text("Sono caduti 250 mm.", facts, question="250 mm?") == []


def test_rain_check_takes_the_question_by_keyword_only() -> None:
    with pytest.raises(TypeError):
        check_rain_text("Sono caduti 250 mm.", [], "250 mm?")  # type: ignore[call-arg]

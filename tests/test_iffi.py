"""How far to trust IFFI in a municipality or a region: to show only.

Moved from Limen (tests/unit/test_affidabilita_iffi.py) with the same cases.
"""

from __future__ import annotations

import pytest

from limen_core.idrogeo_grounding import misattributed_numbers
from limen_core.iffi import NOT_MEASURED_IT, IffiReliability, iffi_reliability


def test_a_municipality_without_dates_says_so_with_the_limits() -> None:
    # Bari (072006) in the ispra-idrogeo table: 9 landslides, none to the day.
    a = iffi_reliability("comuni", "072006")
    assert a is not None
    assert a.frane > 0
    assert a.lettura.startswith(f"In questo comune IFFI censisce {a.frane} frane")
    assert "non sono misurate" in a.lettura
    assert a.lettura_en.startswith("In this municipality IFFI maps")
    assert a.codice == "072006"
    assert "IFFI" in a.fonte and "CC BY-SA 4.0" in a.fonte
    assert len(a.non_misurato) == 4
    assert a.non_misurato == NOT_MEASURED_IT


def test_where_the_inventory_is_thin_the_sentence_says_so() -> None:
    # Sardinia (20): 0.9 landslides per km² in hazard against 25 in Italy.
    a = iffi_reliability("regioni", 20)
    assert a is not None
    assert a.inventario_scarso
    assert a.rispetto_italia is not None and a.rispetto_italia < 0.2
    assert a.frane_per_km2_pericolo is not None
    figure = f"{a.frane_per_km2_pericolo:g}".replace(".", ",")
    assert f"Poche frane censite per il pericolo mappato in questa regione: {figure} per km²" in (
        a.lettura
    )
    assert "può voler dire che si è rilevato poco" in a.lettura
    assert a.lettura.endswith("non sono misurate.")
    assert "Few IFFI landslides for the hazard mapped in this region" in a.lettura_en
    # Tuscany (9) is close to Italy: no extra sentence.
    b = iffi_reliability("regioni", 9)
    assert b is not None and not b.inventario_scarso
    assert "Poche frane" not in b.lettura and "Few IFFI" not in b.lettura_en


def test_a_municipality_is_judged_by_its_province() -> None:
    # Cagliari (092009): the municipality is above Italy, its province at an eighth.
    a = iffi_reliability("comuni", "092009")
    assert a is not None
    assert a.rispetto_italia is not None and a.rispetto_italia > 1
    assert a.provincia_rispetto_italia is not None and a.provincia_rispetto_italia < 0.2
    assert a.inventario_scarso
    assert "per il pericolo mappato in questa provincia" in a.lettura
    assert "mapped in this province" in a.lettura_en
    # Sarno (065135): few landslides for the hazard of the municipality, but not the province.
    b = iffi_reliability("comuni", "065135")
    assert b is not None
    assert b.rispetto_italia is not None and b.rispetto_italia < 0.2
    assert not b.inventario_scarso
    assert "Poche frane" not in b.lettura


def test_unknown_or_missing_codes_give_nothing() -> None:
    assert iffi_reliability("comuni", "999999") is None
    assert iffi_reliability("comuni", None) is None
    assert iffi_reliability("comuni", "non un codice") is None


def test_a_region_has_its_sentence() -> None:
    a = iffi_reliability("regioni", 16)
    assert a is not None
    assert a.lettura.startswith("In questa regione IFFI censisce")
    assert a.livello == "regioni" and a.codice == "16"


def test_the_field_names_are_limen_s_json_contract() -> None:
    # Limen's REST API, its frontend, its prompts and LIMEN_RULES read these names.
    a = iffi_reliability("regioni", 16)
    assert a is not None
    assert set(a.model_dump()) == {
        "livello",
        "codice",
        "nome",
        "frane",
        "densita_km2",
        "quota_datate",
        "quota_al_giorno",
        "frane_al_giorno",
        "quota_modificate_dal_2021",
        "frane_iffi_al_giorno_dal_2018",
        "eventi_dal_2018",
        "frane_per_km2_pericolo",
        "italia_per_km2_pericolo",
        "rispetto_italia",
        "provincia_per_km2_pericolo",
        "provincia_rispetto_italia",
        "inventario_scarso",
        "lettura",
        "lettura_en",
        "non_misurato",
        "aggiornata_al",
        "fonte",
    }
    # Frozen and closed, as in Limen.
    with pytest.raises(ValueError):
        IffiReliability.model_validate({**a.model_dump(), "extra": 1})
    with pytest.raises(ValueError):
        a.frane = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "region",
    [
        16,  # Puglia (also the sentence on the thin inventory)
        7,  # Liguria
        19,  # Sicilia
        20,  # Sardegna (also the sentence on the thin inventory)
    ],
)
def test_the_iffi_reading_has_no_misattributed_numbers(region: int) -> None:
    # The text written from the facts must not raise false alarms.
    a = iffi_reliability("regioni", region)
    assert a is not None
    assert misattributed_numbers(a.lettura, a.model_dump()) == []
    assert misattributed_numbers(a.lettura_en, a.model_dump()) == []
    # And it is not empty by construction: with the figures moved it catches both.
    moved = {**a.model_dump(), "frane": a.frane + 7, "frane_al_giorno": a.frane_al_giorno + 3}
    assert {m.key for m in misattributed_numbers(a.lettura, moved)} == {
        "frane",
        "frane_al_giorno",
    }

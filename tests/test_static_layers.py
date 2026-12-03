from __future__ import annotations

import datetime as dt
import json
import math
from types import SimpleNamespace

import pytest

from limen_core.models.risk import (
    STATIC_LAYERS,
    CellFeatureBundle,
    ComponentBreakdown,
    DynamicInputs,
    LayerSource,
    RainfallSeries,
    StaticFactors,
)
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.static_layers import (
    LITHOLOGY_CLASSES,
    LITHOLOGY_CODES,
    LITHOLOGY_LAYER,
    SLOPE_LAYER,
    from_land_cover,
    from_point_hazard,
    lithology_class,
    percent_share,
    slope_deg,
    twi,
    with_layers,
)


def test_a_slope_is_a_slope_or_unknown() -> None:
    assert slope_deg(11.26) == 11.26
    assert slope_deg(0.0) == 0.0
    for bad in (None, -9999.0, -0.1, 90.5, math.nan, math.inf):
        assert slope_deg(bad) is None


def test_twi() -> None:
    assert twi(100.0, 45.0) == pytest.approx(math.log(100.0))
    assert twi(50.0, 10.0) == pytest.approx(math.log(50.0 / math.tan(math.radians(10.0))))
    # flat, missing, nonsense: unknown, never 0
    for a, b in (
        (100.0, 0.0),
        (None, 10.0),
        (100.0, None),
        (0.0, 10.0),
        (-1.0, 10.0),
        (math.nan, 10.0),
        (100.0, -9999.0),
        (100.0, 90.0),
    ):
        assert twi(a, b) is None


def test_a_percentage_is_a_share_and_a_sentinel_is_unknown() -> None:
    assert percent_share(0.0) == 0.0
    assert percent_share(37.5) == 0.375
    assert percent_share(100.0) == 1.0
    for bad in (None, 254.0, 255.0, -1.0, math.nan):
        assert percent_share(bad) is None


def test_lithology_class() -> None:
    assert lithology_class(code="Ssr") == "Rocce sedimentarie silico-clastiche (Flysch)"
    assert lithology_class("Pyroclastic rocks") == "Rocce piroclastiche"
    assert lithology_class("  Rocce   carbonatiche ") == "Rocce carbonatiche"
    assert lithology_class("Evaporiti", "Xx") == "Evaporiti"  # unknown code: by the title
    assert lithology_class("Granite of somewhere else") is None
    assert lithology_class() is None
    assert set(LITHOLOGY_CODES.values()) <= LITHOLOGY_CLASSES
    assert len(LITHOLOGY_CLASSES) == 19


def test_from_land_cover_keeps_the_edition() -> None:
    answer = {"layer": "HRL_TreeCoverDensity_2018", "edition": "2018", "mean": 42.0}
    assert from_land_cover(answer) == {
        "tree_cover_norm": 0.42,
        "layer_sources": {
            "tree_cover_norm": LayerSource(layer="HRL_TreeCoverDensity_2018", edition="2018")
        },
    }
    sea = from_land_cover(
        {"layer": "HRL_ImperviousnessDensity_2018", "edition": "2018", "mean": None}
    )
    assert sea["imperviousness_norm"] is None
    assert sea["layer_sources"]["imperviousness_norm"].edition == "2018"
    assert from_land_cover({"layer": "CLC2018", "mean": 3}) == {}


def test_from_point_hazard() -> None:
    found = SimpleNamespace(
        slope_deg=20.6, lithology="Siliciclastic sedimentary rocks", lithology_code="Ssr"
    )
    out = from_point_hazard(found)
    assert out["slope_deg"] == 20.6
    assert out["lithology_class"] == "Rocce sedimentarie silico-clastiche (Flysch)"
    assert out["layer_sources"] == {
        "slope_deg": LayerSource(layer=SLOPE_LAYER),
        "lithology_class": LayerSource(layer=LITHOLOGY_LAYER),
    }
    sea = from_point_hazard({"slope_deg": None, "lithology": None, "lithology_code": None})
    assert sea["slope_deg"] is None and "lithology_class" not in sea


def test_with_layers_fills_and_validates() -> None:
    base = StaticFactors(cell_id="c", imperviousness_norm=0.1)
    out = with_layers(
        base,
        from_point_hazard({"slope_deg": 12.0, "lithology": None, "lithology_code": "Cr"}),
        from_land_cover({"layer": "HRL_TreeCoverDensity_2018", "edition": "2018", "mean": 80}),
        {"twi": twi(200.0, 12.0)},
    )
    assert out.slope_deg == 12.0
    assert out.lithology_class == "Rocce carbonatiche"
    assert out.tree_cover_norm == 0.8
    assert out.imperviousness_norm == 0.1  # untouched
    assert out.twi == pytest.approx(math.log(200.0 / math.tan(math.radians(12.0))))
    assert set(out.layer_sources) == {"slope_deg", "lithology_class", "tree_cover_norm"}
    assert base.layer_sources == {}  # frozen: a new model
    with pytest.raises(ValueError):
        with_layers(base, {"tree_cover_norm": 1.5})


def test_every_layer_names_a_field() -> None:
    assert set(STATIC_LAYERS.values()) <= set(StaticFactors.model_fields)


def _score(static: StaticFactors) -> tuple[float, ComponentBreakdown]:
    r = MultiFactorScoringEngine().score(
        CellFeatureBundle(
            aoi_id="a",
            cell_id="c",
            static=static,
            dynamic=DynamicInputs(
                valuation_time=dt.datetime(2026, 10, 15, 12, tzinfo=dt.UTC),
                rainfall=RainfallSeries(),
            ),
        )
    )
    assert isinstance(r.breakdown, ComponentBreakdown)
    return r.score, r.breakdown


def test_the_engine_reports_the_missing_layers_and_scores_as_before() -> None:
    base = StaticFactors(cell_id="c", susc_ispra=0.7, slope_deg=32.0, litho_weight=0.5)
    full = with_layers(
        base,
        {"twi": 7.5},
        from_point_hazard({"slope_deg": 32.0, "lithology": None, "lithology_code": "M"}),
        from_land_cover({"layer": "HRL_TreeCoverDensity_2018", "edition": "2018", "mean": 60}),
        from_land_cover({"layer": "HRL_ImperviousnessDensity_2018", "edition": "2018", "mean": 2}),
    )
    s0, b0 = _score(base)
    s1, b1 = _score(full)
    # The new layers are reported, not scored: S, the score, the reliability do not move.
    assert s1 == s0
    assert b1.s == b0.s
    assert b1.affidabilita() == b0.affidabilita()
    assert b0.static_terms.strati_ignoti == (
        "twi",
        "lithology_class",
        "imperviousness",
        "tree_cover",
    )
    assert b1.static_terms.strati_ignoti == ()
    # The payload carries them, and reads them back from JSON.
    payload = json.loads(json.dumps(b0.factors_payload()))
    assert payload["static_terms"]["strati_ignoti"] == list(b0.static_terms.strati_ignoti)
    back = ComponentBreakdown.from_factors(payload)
    assert back.static_terms.strati_ignoti == b0.static_terms.strati_ignoti


def test_a_row_without_the_layers_recorded_keeps_its_keys() -> None:
    _, b = _score(StaticFactors(cell_id="c"))
    old = b.model_copy(
        update={"static_terms": b.static_terms.model_copy(update={"strati_ignoti": None})}
    )
    assert "strati_ignoti" not in old.factors_payload()["static_terms"]

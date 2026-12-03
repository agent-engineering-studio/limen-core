"""Every landslide fallback is a signal (#21).

National threshold, PAI missing, flood hazard unknown: each one still gives
the number it gave (the national curve, a PAI term of 0, H = 0), and each one
now says so in ``segnali()`` and lowers ``affidabilita()``. Like every other
signal, ``True`` is the real thing and ``False`` the fallback.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    LANDSLIDE_FALLBACKS,
    CellFeatureBundle,
    ComponentBreakdown,
    DynamicInputs,
    RainfallSample,
    RainfallSeries,
    StaticFactors,
    breakdown_from_factors,
    segnali_da_factors,
)
from limen_core.scoring.caine import curva_regionale
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.regional_thresholds import load_regional_thresholds

T = dt.datetime(2026, 10, 15, 12, tzinfo=dt.UTC)
_RAIN = [0.0] * 10 + [2.0, 8.0, 15.0, 22.0, 18.0, 9.0, 4.0, 1.0]

_STATIC = StaticFactors(
    cell_id="c",
    susc_ispra=0.7,
    iffi_density_500=3.0,
    slope_deg=32.0,
    pai_class_norm=0.6,
    litho_weight=0.5,
    flood_hazard_norm=0.3,
)
_DYN = DynamicInputs(
    valuation_time=T,
    rainfall=RainfallSeries(
        samples=tuple(
            RainfallSample(timestamp=T - dt.timedelta(hours=len(_RAIN) - 1 - i), precipitation_mm=v)
            for i, v in enumerate(_RAIN)
        )
    ),
    api_30_mm=120.0,
    soil_moisture_0_7=0.38,
    flood_forecast_rain_72h_mm=120.0,
)


def _score(
    engine: MultiFactorScoringEngine,
    *,
    aoi: str = "it-calabria",
    macroregion: str | None = None,
    **static: object,
) -> ComponentBreakdown:
    bundle = CellFeatureBundle(
        aoi_id=aoi,
        cell_id="c",
        static=_STATIC.model_copy(update=static),
        dynamic=_DYN,
        macroregion=macroregion,
    )
    return engine.score(bundle).breakdown


def _fallbacks(b: ComponentBreakdown) -> dict[str, bool]:
    return {k: v for k, v in b.segnali().items() if k in LANDSLIDE_FALLBACKS}


@pytest.fixture(scope="module")
def engine() -> MultiFactorScoringEngine:
    return MultiFactorScoringEngine()


def test_a_cell_without_fallbacks(engine: MultiFactorScoringEngine) -> None:
    b = _score(engine)
    assert _fallbacks(b) == dict.fromkeys(LANDSLIDE_FALLBACKS, True)
    rel = b.affidabilita()
    assert rel is not None and rel.score == 1.0


# ------------------------------------------------------------ soglia nazionale


def test_an_aoi_without_a_macroregion_uses_the_national_curve_and_says_so(
    engine: MultiFactorScoringEngine,
) -> None:
    b = _score(engine, aoi="it-nowhere")
    assert b.segnali()["soglia_regionale"] is False
    rel = b.affidabilita()
    assert rel is not None
    assert rel.measured and rel.score == 0.5
    assert any("soglia nazionale" in r for r in rel.reasons)


def test_an_unknown_macroregion_name_is_the_national_curve(
    engine: MultiFactorScoringEngine,
) -> None:
    unknown = _score(engine, macroregion="atlantis")
    national = _score(engine, macroregion="italy_default")
    assert unknown.segnali()["soglia_regionale"] is False
    assert national.segnali()["soglia_regionale"] is False
    # The number is the national one, as before: only the flag is new.
    assert unknown.m == national.m and unknown.h == national.h


def test_a_flood_forecast_block_without_the_region_is_a_fallback_too() -> None:
    t = load_regional_thresholds()
    assert t.flood_forecast is not None
    ff = t.flood_forecast.model_copy(
        update={"macroregions": {"italy_default": t.flood_forecast.macroregions["italy_default"]}}
    )
    engine = MultiFactorScoringEngine(t.model_copy(update={"flood_forecast": ff}))
    assert _score(engine).segnali()["soglia_regionale"] is False


def test_curva_regionale() -> None:
    caine = load_regional_thresholds().caine
    assert curva_regionale(caine, "southern_italy")
    assert not curva_regionale(caine, "italy_default")
    assert not curva_regionale(caine, "atlantis")


# ------------------------------------------------------------ PAI assente


def test_a_cell_without_pai_says_so(engine: MultiFactorScoringEngine) -> None:
    b = _score(engine, pai_class_norm=None)
    assert b.static_terms.pai == 0.0
    assert b.segnali()["pai"] is False
    rel = b.affidabilita()
    assert rel is not None
    assert rel.score == pytest.approx(0.8)
    assert sum("PAI assente" in r for r in rel.reasons) == 1


# ------------------------------------------------------------ pericolo sconosciuto


def test_an_unknown_flood_hazard_is_h_zero_and_says_so(engine: MultiFactorScoringEngine) -> None:
    b = _score(engine, flood_hazard_norm=None)
    assert b.h == 0.0
    assert b.segnali()["pericolo_idraulico"] is False
    rel = b.affidabilita()
    assert rel is not None
    assert rel.score == 0.5
    assert any("pericolo idraulico sconosciuto" in r for r in rel.reasons)


def test_every_fallback_at_once(engine: MultiFactorScoringEngine) -> None:
    b = _score(engine, aoi="it-nowhere", pai_class_norm=None, flood_hazard_norm=None)
    assert _fallbacks(b) == dict.fromkeys(LANDSLIDE_FALLBACKS, False)
    rel = b.affidabilita()
    assert rel is not None
    assert rel.measured and rel.score == 0.0
    # A fallback lowers the reliability; it does not make the rain unmeasured.
    assert b.measured() is True


# ------------------------------------------------------------ numbers, persistence


#: ``(score, m, h)`` of the same bundles before #19/#21 (main at d116117, same as 0.14.0
#: b5b0bca): the flags must not move a single bit.
_BEFORE: dict[str, tuple[float, float, float]] = {
    "regional": (0.4670516160918878, 0.6646373444954707, 0.41870872090109323),
    "national": (0.46958371288393264, 0.6719725276320268, 0.4053095054818394),
    "atlantis": (0.46958371288393264, 0.6719725276320268, 0.4053095054818394),
    "no_pai": (0.41980161609188776, 0.6646373444954707, 0.41870872090109323),
    "no_hazard": (0.454490354464855, 0.6646373444954707, 0.0),
    "all": (0.41017442771947743, 0.6719725276320268, 0.0),
}
_CASES: dict[str, tuple[str, str | None, dict[str, object]]] = {
    "regional": ("it-calabria", None, {}),
    "national": ("it-nowhere", None, {}),
    "atlantis": ("it-calabria", "atlantis", {}),
    "no_pai": ("it-calabria", None, {"pai_class_norm": None}),
    "no_hazard": ("it-calabria", None, {"flood_hazard_norm": None}),
    "all": ("it-nowhere", None, {"pai_class_norm": None, "flood_hazard_norm": None}),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_flags_do_not_move_the_number(engine: MultiFactorScoringEngine, case: str) -> None:
    aoi, macroregion, static = _CASES[case]
    bundle = CellFeatureBundle(
        aoi_id=aoi,
        cell_id="c",
        static=_STATIC.model_copy(update=static),
        dynamic=_DYN,
        macroregion=macroregion,
    )
    r = engine.score(bundle)
    # To the last digits a libm can differ in, as in test_missing_inputs.
    assert (r.score, r.breakdown.m, r.breakdown.h) == pytest.approx(
        _BEFORE[case], rel=1e-12, abs=1e-15
    )


def test_the_fallbacks_survive_jsonb(engine: MultiFactorScoringEngine) -> None:
    b = _score(engine, aoi="it-nowhere", pai_class_norm=None, flood_hazard_norm=None)
    through_postgres = json.loads(json.dumps(b.factors_payload()))
    assert set(through_postgres) == {"s", "m", "e", "f", "h", "static_terms", "meteo_terms"}
    back = breakdown_from_factors(HazardType.LANDSLIDE, through_postgres)
    assert back.segnali() == b.segnali()
    assert back.affidabilita() == b.affidabilita()
    assert segnali_da_factors(HazardType.LANDSLIDE, through_postgres) == b.segnali()

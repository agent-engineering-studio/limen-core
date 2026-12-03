"""The landslide score says when its inputs are missing (#19).

A radar or Open-Meteo outage must not look like dry weather. The numbers the
engine computes do not move -- not for fully measured inputs, and not for
missing ones either (a rain not read still counts 0, an API or a soil moisture
not read the neutral 0.5, a static term without its layer 0) -- but the
breakdown now says which of them are placeholders: ``measured()``,
``segnali()``, ``static_terms.ignoti`` and ``affidabilita()``.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest
from limen_common import Level

from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    LANDSLIDE_SIGNALS,
    STATIC_TERMS,
    CellFeatureBundle,
    ComponentBreakdown,
    DynamicInputs,
    MeteoBreakdown,
    RainfallSample,
    RainfallSeries,
    StaticBreakdown,
    StaticFactors,
    breakdown_from_factors,
    segnali_da_factors,
)
from limen_core.models.sensor import SensorFeatures
from limen_core.scoring.caine import reconstruct_events
from limen_core.scoring.engine import MultiFactorScoringEngine

T = dt.datetime(2026, 10, 15, 12, tzinfo=dt.UTC)
_RAIN = [0.0] * 30 + [2.0, 8.0, 15.0, 22.0, 18.0, 9.0, 4.0, 1.0, 0.0, 0.0]


def _series(values: list[float | None]) -> RainfallSeries:
    n = len(values)
    return RainfallSeries(
        samples=tuple(
            RainfallSample(timestamp=T - dt.timedelta(hours=n - 1 - i), precipitation_mm=v)
            for i, v in enumerate(values)
        )
    )


_STATIC = StaticFactors(
    cell_id="c",
    susc_ispra=0.7,
    iffi_density_500=3.0,
    slope_deg=32.0,
    pai_class_norm=0.6,
    litho_weight=0.5,
    flood_hazard_norm=0.3,
    pioggia_riferimento_mm=80.0,
)
_DYN = DynamicInputs(
    valuation_time=T,
    rainfall=_series(list(_RAIN)),
    api_30_mm=120.0,
    api_baseline_mm=60.0,
    soil_moisture_0_7=0.38,
    snow_depth_m=0.2,
)


def _bundle(static: StaticFactors = _STATIC, **dynamic: object) -> CellFeatureBundle:
    return CellFeatureBundle(
        aoi_id="a", cell_id="c", static=static, dynamic=_DYN.model_copy(update=dynamic)
    )


_CASES: dict[str, CellFeatureBundle] = {
    "full": _bundle(),
    "no_rain": _bundle(rainfall=RainfallSeries()),
    "no_api_soil": _bundle(api_30_mm=None, soil_moisture_0_7=None),
    "no_static": _bundle(StaticFactors(cell_id="c")),
    "sensor": _bundle(
        sensor_features=SensorFeatures(bucket=T, rainfall_mm=40.0, soil_moisture=0.4)
    ),
}

#: The scores of the same bundles before #19 (main at d116117, with #20's sensor
#: scales), as
#: ``repr`` of the floats: the flags must not move a single bit.
_BEFORE: dict[str, tuple[float, float, float]] = {
    "full": (0.5954246266147063, 0.9944730248700989, 0.5389583333333334),
    "no_rain": (0.3576746266147063, 0.40009802487009893, 0.5389583333333334),
    "no_api_soil": (0.5453854166666667, 0.869375, 0.5389583333333334),
    "no_static": (0.33722527623651327, 0.8430631905912831, 0.0),
    "sensor": (0.5563419120370608, 0.8967662384259852, 0.5389583333333334),
}


@pytest.fixture(scope="module")
def engine() -> MultiFactorScoringEngine:
    return MultiFactorScoringEngine()


def _giorno(b: ComponentBreakdown) -> dict[str, bool]:
    """The day's signals only: the fallbacks (#21) have their own tests."""
    return {k: v for k, v in b.segnali().items() if k in LANDSLIDE_SIGNALS}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_numbers_are_those_of_before(engine: MultiFactorScoringEngine, case: str) -> None:
    r = engine.score(_CASES[case])
    # Same numbers as before, to the last digits a libm can differ in
    # (the sensor case goes through log10 and differs in its last bits on Linux).
    assert (r.score, r.breakdown.m, r.breakdown.s) == pytest.approx(
        _BEFORE[case], rel=1e-12, abs=1e-15
    )


def test_fully_measured_says_so(engine: MultiFactorScoringEngine) -> None:
    # An AOI with its own curve: no fallback either (#21).
    b = engine.score(
        CellFeatureBundle(aoi_id="it-calabria", cell_id="c", static=_STATIC, dynamic=_DYN)
    ).breakdown
    assert b.measured() is True
    assert _giorno(b) == dict.fromkeys(LANDSLIDE_SIGNALS, True)
    assert all(b.segnali().values())
    assert b.static_terms.ignoti == ()
    rel = b.affidabilita()
    assert rel is not None
    assert rel.measured and rel.score == 1.0 and rel.reasons == ()


def test_rain_series_removed_is_not_measured(engine: MultiFactorScoringEngine) -> None:
    b = engine.score(_CASES["no_rain"]).breakdown
    assert b.measured() is False
    assert _giorno(b) == {"pioggia": False, "api": True, "umidita_suolo": True}
    rel = b.affidabilita()
    assert rel is not None
    assert rel.measured is False and rel.level is Level.NONE
    assert any("pioggia" in r for r in rel.reasons)


def test_a_series_of_hours_all_unmeasured_is_a_rain_not_read(
    engine: MultiFactorScoringEngine,
) -> None:
    gaps = _bundle(rainfall=_series([None] * 24))
    dry = _bundle(rainfall=_series([0.0] * 24))
    assert engine.score(gaps).breakdown.measured() is False
    # A dry day is measured: it is the calm cell, and it is right to say so.
    assert engine.score(dry).breakdown.measured() is True
    # Hours all unmeasured score as an empty series, not as a dry one: the
    # `cumulata` gate stays open, as it does for a rain not read (#676).
    assert engine.score(gaps).score == engine.score(_CASES["no_rain"]).score
    assert engine.score(dry).score < engine.score(gaps).score


def test_api_and_soil_placeholders_are_flagged(engine: MultiFactorScoringEngine) -> None:
    b = engine.score(_CASES["no_api_soil"]).breakdown
    # The 0.5 is still there...
    assert b.meteo_terms.api_factor == 0.5
    assert b.meteo_terms.soil_factor == 0.5
    # ...but not without a signal saying it is a placeholder.
    assert b.measured() is True
    assert _giorno(b) == {"pioggia": True, "api": False, "umidita_suolo": False}
    rel = b.affidabilita()
    assert rel is not None
    assert rel.score == pytest.approx(1 / 3)
    assert sum("0,5" in r for r in rel.reasons) == 2


def test_missing_static_terms_are_unknown_not_zero(engine: MultiFactorScoringEngine) -> None:
    b = engine.score(_CASES["no_static"]).breakdown
    assert b.static_terms.ignoti == STATIC_TERMS
    assert b.static_terms.susc_ispra == 0.0  # the number stays, the flag says why
    rel = b.affidabilita()
    assert rel is not None
    assert rel.measured and rel.score == 0.0
    assert sum("ignoto" in r or "PAI" in r for r in rel.reasons) == len(STATIC_TERMS)


def test_a_sensor_measures_what_it_replaces(engine: MultiFactorScoringEngine) -> None:
    b = engine.score(
        _bundle(
            rainfall=RainfallSeries(),
            soil_moisture_0_7=None,
            sensor_features=SensorFeatures(bucket=T, rainfall_mm=40.0, soil_moisture=0.4),
        )
    ).breakdown
    assert _giorno(b) == {"pioggia": True, "api": True, "umidita_suolo": True}


# ------------------------------------------------------------ the rain gaps


def test_unmeasured_hours_do_not_split_an_event() -> None:
    wet = [5.0, 6.0]
    zeros = _series([*wet, *[0.0] * 8, *wet])
    gaps = _series([*wet, *[None] * 8, *wet])
    by_zeros = reconstruct_events(zeros.samples, no_rain_break_hours=6, min_event_mm=2.0)
    by_gaps = reconstruct_events(gaps.samples, no_rain_break_hours=6, min_event_mm=2.0)
    assert len(by_zeros) == 2
    assert len(by_gaps) == 1
    assert by_gaps[0].unmeasured_hours == 8
    assert by_gaps[0].total_mm == 22.0
    assert gaps.total_mm == 22.0 and gaps.unmeasured_hours == 8 and gaps.measured


def test_an_event_with_gaps_is_a_lower_bound(engine: MultiFactorScoringEngine) -> None:
    rain: list[float | None] = list(_RAIN)
    rain[33] = None  # the wettest hour, not measured
    b = engine.score(_bundle(rainfall=_series(rain))).breakdown
    evento = b.meteo_terms.evento_pioggia
    assert evento is not None
    assert evento.ore_non_misurate == 1 and evento.al_minimo
    assert b.measured() is True
    rel = b.affidabilita()
    assert rel is not None
    assert any("minimo" in r for r in rel.reasons)


def test_an_unmeasured_hour_at_the_border_makes_a_lower_bound(
    engine: MultiFactorScoringEngine,
) -> None:
    rain: list[float | None] = list(_RAIN)
    rain[-1] = None  # after the event, within the dry break: it may not be over
    evento = engine.score(_bundle(rainfall=_series(rain))).breakdown.meteo_terms.evento_pioggia
    assert evento is not None
    assert evento.ore_non_misurate == 0
    assert evento.bordi_non_misurati and evento.al_minimo


def test_a_fully_measured_event_is_not_a_lower_bound(engine: MultiFactorScoringEngine) -> None:
    evento = engine.score(_CASES["full"]).breakdown.meteo_terms.evento_pioggia
    assert evento is not None
    assert not evento.al_minimo


# ------------------------------------------------------------ persistence


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_flags_survive_jsonb(engine: MultiFactorScoringEngine, case: str) -> None:
    b = engine.score(_CASES[case]).breakdown
    payload = b.factors_payload()
    # The top-level shape of `factors` is closed: the flags go inside.
    assert set(payload) == {"s", "m", "e", "f", "h", "static_terms", "meteo_terms"}
    through_postgres = json.loads(json.dumps(payload))
    back = breakdown_from_factors(HazardType.LANDSLIDE, through_postgres)
    assert back.segnali() == b.segnali()
    assert back.measured() == b.measured()
    assert back.affidabilita() == b.affidabilita()
    assert segnali_da_factors(HazardType.LANDSLIDE, through_postgres) == b.segnali()


def test_a_row_written_before_reads_as_before() -> None:
    old = {
        "s": 0.4,
        "m": 0.3,
        "e": 0.0,
        "f": 0.0,
        "h": 0.0,
        "static_terms": {
            "susc_ispra": 0.4,
            "iffi_density": 0.2,
            "slope": 0.5,
            "pai": 0.3,
            "litho_weight": 0.6,
        },
        "meteo_terms": {
            "caine_excess": 0.0,
            "caine_norm": 0.0,
            "api_factor": 0.5,
            "soil_factor": 0.5,
            "snow_factor": 0.0,
            "riduzione_sismica": 0.0,
            "measured_overrides": [],
        },
    }
    b = breakdown_from_factors(HazardType.LANDSLIDE, old)
    assert isinstance(b, ComponentBreakdown)
    # It did not record its signals: none, not invented, and measured as before.
    assert b.segnali() == {}
    assert b.measured() is True
    assert b.affidabilita() is None
    assert b.static_terms.ignoti is None


def test_a_breakdown_without_flags_keeps_its_payload() -> None:
    b = ComponentBreakdown(
        s=0.4,
        m=0.3,
        e=0.0,
        f=0.0,
        h=0.0,
        static_terms=StaticBreakdown(
            susc_ispra=0.4, iffi_density=0.2, slope=0.5, pai=0.3, litho_weight=0.6
        ),
        meteo_terms=MeteoBreakdown(
            caine_excess=0.1, caine_norm=0.2, api_factor=0.3, soil_factor=0.4
        ),
    )
    payload = b.factors_payload()
    assert "ignoti" not in payload["static_terms"]
    assert "segnali" not in payload["meteo_terms"]

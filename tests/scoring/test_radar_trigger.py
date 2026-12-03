"""The landslide trigger on radar rain, each rain against its own line (#25).

A series whose hours say they are radar (``radar_sri``) or Merging rain is
read by rain: the radar hours against the line rainfall-thresholds fitted on
radar rain, the model hours (the forecast after the valuation time) against
the Caine curve of the calibration, as before. A series without such hours
scores exactly as before.
"""

from __future__ import annotations

import datetime as dt
import json
import math

import pytest
from rainfall_thresholds import PowerLawThreshold, choose_threshold

from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    CellFeatureBundle,
    ComponentBreakdown,
    DynamicInputs,
    RainfallSample,
    RainfallSeries,
    RainKind,
    SeismicHistoryEvent,
    StaticFactors,
    breakdown_from_factors,
)
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.regional_thresholds import (
    SogliaPioggiaSismica,
    load_regional_thresholds,
)

T = dt.datetime(2026, 10, 15, 12, tzinfo=dt.UTC)

#: 24 hours to T: ten hours of 1 mm, under the gauge curve, over the radar line.
_PAST = [0.0] * 14 + [1.0] * 10
#: 12 hours after T: the forecast, dry by default.
_AHEAD = [0.0] * 12

_ENGINE = MultiFactorScoringEngine()


def _series(
    past: list[float | None],
    ahead: list[float | None],
    *,
    rain_past: RainKind | None,
    rain_ahead: RainKind | None,
) -> RainfallSeries:
    n = len(past)
    return RainfallSeries(
        samples=tuple(
            RainfallSample(
                timestamp=T - dt.timedelta(hours=n - 1 - i), precipitation_mm=v, rain=rain_past
            )
            for i, v in enumerate(past)
        )
        + tuple(
            RainfallSample(
                timestamp=T + dt.timedelta(hours=i + 1), precipitation_mm=v, rain=rain_ahead
            )
            for i, v in enumerate(ahead)
        )
    )


def _bundle(series: RainfallSeries, *, aoi: str = "it-liguria") -> CellFeatureBundle:
    # No `pioggia_riferimento_mm`: the trigger is Caine, not the relative cumulata.
    return CellFeatureBundle(
        aoi_id=aoi,
        cell_id="c",
        static=StaticFactors(cell_id="c", iffi_density_500=3.0, slope_deg=30.0),
        dynamic=DynamicInputs(
            valuation_time=T, rainfall=series, api_30_mm=90.0, soil_moisture_0_7=0.35
        ),
    )


def _breakdown(bundle: CellFeatureBundle) -> ComponentBreakdown:
    return _ENGINE.score(bundle).breakdown


@pytest.mark.parametrize("label", [None, "model", "gauges"])
def test_without_radar_hours_the_score_is_todays(label: RainKind | None) -> None:
    before = _ENGINE.score(_bundle(_series(_PAST, _AHEAD, rain_past=None, rain_ahead=None)))
    ahead: RainKind | None = "model" if label == "gauges" else label
    labelled = _ENGINE.score(_bundle(_series(_PAST, _AHEAD, rain_past=label, rain_ahead=ahead)))
    assert labelled.score == pytest.approx(before.score, rel=1e-12)
    assert labelled.breakdown.meteo_terms == before.breakdown.meteo_terms
    assert labelled.breakdown.meteo_terms.per_pioggia is None
    assert labelled.breakdown.factors_payload() == before.breakdown.factors_payload()


def test_radar_hours_are_read_against_the_radar_line() -> None:
    gauge = _breakdown(_bundle(_series(_PAST, _AHEAD, rain_past=None, rain_ahead=None)))
    radar = _breakdown(_bundle(_series(_PAST, _AHEAD, rain_past="radar_sri", rain_ahead="model")))
    # 10 mm in 10 h is under the gauge curve of the north...
    assert gauge.meteo_terms.caine_excess == 0.0
    line = choose_threshold("Liguria", rain="radar_sri")
    assert line.calibrated and line.threshold.rain == "radar_sri"
    expected = line.threshold.exceedance(1.0, 10.0)
    assert expected > 0.0  # ...and over the line fitted on radar rain in Liguria
    per = radar.meteo_terms.per_pioggia
    assert per is not None
    assert [p.pioggia for p in per] == ["radar_sri", "model"]
    r, m = per
    assert r.soglia_fonte == "rainfall-thresholds" and r.area == "Liguria"
    assert r.soglia_tarata is True and r.radar_gauge_factor == 1.0 and r.motivi == ()
    assert r.soglia_alpha == line.threshold.alpha and r.soglia_beta == line.threshold.beta
    assert r.caine_excess == pytest.approx(expected, rel=1e-12)
    assert r.evento_pioggia is not None and r.evento_pioggia.cumulata_mm == pytest.approx(10.0)
    # The forecast is dry: the model has no event, and its hours before T are
    # the radar's, not the model's.
    assert m.soglia_fonte == "caine" and m.area == "northern_italy" and m.soglia_tarata is None
    assert m.caine_excess == 0.0 and m.evento_pioggia is None
    assert radar.meteo_terms.caine_excess == r.caine_excess
    assert radar.meteo_terms.evento_pioggia == r.evento_pioggia
    assert radar.meteo_terms.caine_norm == pytest.approx(min(1.0, expected), rel=1e-12)
    assert radar.m > gauge.m


def test_the_forecast_after_now_keeps_the_caine_curve() -> None:
    ahead = [0.0] + [12.0] * 6 + [0.0] * 5
    b = _breakdown(_bundle(_series([0.0] * 24, ahead, rain_past="radar_sri", rain_ahead="model")))
    per = b.meteo_terms.per_pioggia
    assert per is not None
    r, m = per
    assert r.caine_excess == 0.0 and r.evento_pioggia is None
    t = load_regional_thresholds().caine.macroregions["northern_italy"]
    curve = PowerLawThreshold(alpha=t.alpha, beta=t.beta)
    assert m.caine_excess == pytest.approx(curve.exceedance(12.0, 6.0), rel=1e-12)
    assert m.soglia_alpha == t.alpha
    assert b.meteo_terms.caine_excess == m.caine_excess
    assert b.meteo_terms.evento_pioggia == m.evento_pioggia


def test_an_hour_the_radar_did_not_read_is_not_measured_for_it() -> None:
    # The model filled an hour inside the radar event: for the radar it is a gap.
    past = list(_PAST)
    labels: list[RainKind] = ["radar_sri"] * 24
    labels[18] = "model"
    samples = tuple(
        RainfallSample(timestamp=T - dt.timedelta(hours=23 - i), precipitation_mm=v, rain=lab)
        for i, (v, lab) in enumerate(zip(past, labels, strict=True))
    )
    b = _breakdown(_bundle(RainfallSeries(samples=samples)))
    per = b.meteo_terms.per_pioggia
    assert per is not None
    r = per[0]
    assert r.evento_pioggia is not None
    assert r.evento_pioggia.ore_non_misurate == 1
    assert r.evento_pioggia.cumulata_mm == pytest.approx(9.0)
    assert b.affidabilita() is not None


def test_merging_has_no_line_of_its_own_and_says_so() -> None:
    b = _breakdown(_bundle(_series(_PAST, _AHEAD, rain_past="merging", rain_ahead="model")))
    per = b.meteo_terms.per_pioggia
    assert per is not None
    g = per[0]
    gauge_line = choose_threshold("Liguria", rain="merging").threshold
    assert gauge_line.rain == "gauges"
    assert g.pioggia == "merging" and g.soglia_tarata is False and g.motivi
    assert g.radar_gauge_factor == 1.0 and g.soglia_alpha == gauge_line.alpha
    rel = b.affidabilita()
    assert rel is not None
    assert any("merging non tarata" in m for m in rel.reasons)


def test_a_factor_bridges_the_gauge_line_only_where_no_radar_line_exists() -> None:
    t = load_regional_thresholds()
    caine = t.caine.model_copy(update={"radar_gauge_factor": {"merging": 0.5, "radar_sri": 0.5}})
    engine = MultiFactorScoringEngine(t.model_copy(update={"caine": caine}))
    merging = engine.score(
        _bundle(_series(_PAST, _AHEAD, rain_past="merging", rain_ahead="model"))
    ).breakdown.meteo_terms.per_pioggia
    radar = engine.score(
        _bundle(_series(_PAST, _AHEAD, rain_past="radar_sri", rain_ahead="model"))
    ).breakdown.meteo_terms.per_pioggia
    assert merging is not None and radar is not None
    gauge_line = choose_threshold("Liguria", rain="merging").threshold
    assert merging[0].radar_gauge_factor == 0.5
    assert merging[0].soglia_alpha == pytest.approx(gauge_line.alpha * 0.5, rel=1e-12)
    # Liguria has a line fitted on radar rain: no factor.
    assert radar[0].radar_gauge_factor == 1.0
    assert radar[0].soglia_alpha == choose_threshold("Liguria", rain="radar_sri").threshold.alpha


def test_an_aoi_without_a_region_takes_the_line_of_its_macroregion() -> None:
    per = _breakdown(
        _bundle(_series(_PAST, _AHEAD, rain_past="radar_sri", rain_ahead=None), aoi="an-aoi")
    ).meteo_terms.per_pioggia
    assert per is not None
    # Without `macroregion_by_aoi` for it, the AOI is `italy_default`: the line of Italy.
    assert per[0].area == "italy"
    assert per[0].soglia_alpha == choose_threshold(None, rain="radar_sri").threshold.alpha
    region = _breakdown(
        _bundle(_series(_PAST, _AHEAD, rain_past="radar_sri", rain_ahead=None), aoi="it-calabria")
    ).meteo_terms.per_pioggia
    assert region is not None
    # Calabria has too few radar landslides: the line of the south, not calibrated there.
    assert region[0].area == "Calabria" and region[0].soglia_tarata is False
    assert region[0].soglia_alpha == choose_threshold("Calabria", rain="radar_sri").threshold.alpha


def test_observed_rain_cannot_be_after_the_valuation_time() -> None:
    late = _series(_PAST, [1.0], rain_past="radar_sri", rain_ahead="merging")
    with pytest.raises(ValueError, match="after the valuation time"):
        DynamicInputs(valuation_time=T, rainfall=late)
    # A forecast is model rain, and model rain may be after it.
    DynamicInputs(
        valuation_time=T, rainfall=_series(_PAST, [1.0], rain_past="radar_sri", rain_ahead="model")
    )


def test_the_payload_round_trips_and_old_rows_still_load() -> None:
    b = _breakdown(_bundle(_series(_PAST, _AHEAD, rain_past="merging", rain_ahead="model")))
    payload = json.loads(json.dumps(b.factors_payload()))
    assert "per_pioggia" in payload["meteo_terms"]
    back = breakdown_from_factors(HazardType.LANDSLIDE, payload)
    assert isinstance(back, ComponentBreakdown)
    assert back.meteo_terms == b.meteo_terms
    old = _breakdown(_bundle(_series(_PAST, _AHEAD, rain_past=None, rain_ahead=None)))
    old_payload = json.loads(json.dumps(old.factors_payload()))
    assert "per_pioggia" not in old_payload["meteo_terms"]
    assert ComponentBreakdown.from_factors(old_payload).meteo_terms.per_pioggia is None


def test_an_earthquake_lowers_the_radar_line_too() -> None:
    t = load_regional_thresholds()
    seismic = t.seismic.model_copy(
        update={
            "soglia_pioggia": SogliaPioggiaSismica(
                riduzione_max=0.3, memoria_giorni=30.0, lookback_giorni=60
            )
        }
    )
    engine = MultiFactorScoringEngine(t.model_copy(update={"seismic": seismic}))
    series = _series(_PAST, _AHEAD, rain_past="radar_sri", rain_ahead="model")
    quake = SeismicHistoryEvent(
        event_id="q",
        origin_time=T - dt.timedelta(days=2),
        magnitude=6.0,
        distance_km=5.0,
        pga_g=0.4,
    )
    b = _bundle(series).model_copy(
        update={"dynamic": _bundle(series).dynamic.model_copy(update={"seismic_history": (quake,)})}
    )
    m = engine.score(b).breakdown.meteo_terms
    assert m.riduzione_sismica > 0.0
    assert m.per_pioggia is not None
    line = choose_threshold("Liguria", rain="radar_sri").threshold
    assert m.per_pioggia[0].soglia_alpha == pytest.approx(
        line.alpha * (1.0 - m.riduzione_sismica), rel=1e-12
    )
    assert math.isfinite(m.caine_excess)

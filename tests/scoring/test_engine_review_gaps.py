"""What the forecasting review found untested (#29).

``flood_forecast_bonus`` (the H uplift of the landslide engine), the flood
engine's ``rarity_trigger`` and its nowcast merge had no test of their own:
only ``score_many`` invariance touched them. Each case below pins the
behaviour the code has today.
"""

from __future__ import annotations

import datetime as dt
import math

import pytest

from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    CellFeatureBundle,
    DynamicInputs,
    RainfallSeries,
    StaticFactors,
)
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.flood.engine import FloodScoringEngine
from limen_core.scoring.flood.trigger import rarity_trigger
from limen_core.scoring.flood_forecast import flood_forecast_bonus
from limen_core.scoring.regional_thresholds import (
    FloodForecastBlock,
    FloodThresholds,
    NowcastBlock,
    RaritaBlock,
    load_hazard_thresholds,
    load_regional_thresholds,
)

NOW = dt.datetime(2026, 10, 1, 12, tzinfo=dt.UTC)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


# --------------------------------------------------------------------------- flood_forecast_bonus


def _ff() -> FloodForecastBlock:
    cfg = load_regional_thresholds().flood_forecast
    assert cfg is not None
    return cfg


def _bonus(**kw: object) -> float:
    args: dict[str, object] = {
        "rain_72h_mm": None,
        "river_discharge_ratio": None,
        "coastal_surge_norm": None,
        "flood_hazard_norm": 0.5,
        "macroregion": "italy_default",
        "cfg": _ff(),
    }
    args.update(kw)
    return flood_forecast_bonus(**args)  # type: ignore[arg-type]


def test_bonus_is_zero_without_static_hazard() -> None:
    for hazard in (None, 0.0):
        assert _bonus(flood_hazard_norm=hazard, rain_72h_mm=300.0, coastal_surge_norm=1.0) == 0.0


def test_bonus_is_zero_without_any_forecast_signal() -> None:
    assert _bonus() == 0.0


def test_a_zero_reading_is_a_reading() -> None:
    # #26: 0.0 is a dry forecast or a dry river, not a missing input: it goes
    # through the sigmoid like 0.1 mm would (before, it counted as None).
    cfg = _ff()
    mr = cfg.macroregions["italy_default"]
    pluvial = _sigmoid(-mr.center_mm / mr.steepness_mm)
    fluvial = _sigmoid(-cfg.discharge_ratio_center / cfg.discharge_ratio_steepness)
    assert _bonus(rain_72h_mm=0.0) == pytest.approx(cfg.hazard_uplift * 0.5 * pluvial, rel=1e-12)
    assert _bonus(river_discharge_ratio=0.0) == pytest.approx(
        cfg.hazard_uplift * 0.5 * fluvial, rel=1e-12
    )
    # The example of the CHANGELOG: 0.5 · 0.5 · sigmoid(-2.5) = 0.01896.
    assert _bonus(rain_72h_mm=0.0, river_discharge_ratio=0.0) == pytest.approx(
        0.018964545005, rel=1e-9
    )
    # Continuous: 0.0 and a trace of rain differ by a trace.
    assert _bonus(rain_72h_mm=0.0) == pytest.approx(_bonus(rain_72h_mm=1e-9), rel=1e-6)


def test_bonus_is_uplift_times_hazard_times_strongest_signal() -> None:
    cfg = _ff()
    mr = cfg.macroregions["italy_default"]
    rain, ratio, surge = 120.0, 1.5, 0.2
    pluvial = _sigmoid((rain - mr.center_mm) / mr.steepness_mm)
    fluvial = _sigmoid((ratio - cfg.discharge_ratio_center) / cfg.discharge_ratio_steepness)
    expected = cfg.hazard_uplift * 0.5 * max(pluvial, fluvial, surge)
    got = _bonus(rain_72h_mm=rain, river_discharge_ratio=ratio, coastal_surge_norm=surge)
    assert got == pytest.approx(expected, abs=1e-15)


def test_coastal_signal_is_clamped() -> None:
    cfg = _ff()
    assert _bonus(coastal_surge_norm=3.0) == pytest.approx(cfg.hazard_uplift * 0.5)
    assert _bonus(coastal_surge_norm=-1.0) == 0.0


def test_unknown_macroregion_falls_back_to_italy_default() -> None:
    a = _bonus(rain_72h_mm=100.0, macroregion="atlantis")
    b = _bonus(rain_72h_mm=100.0, macroregion="italy_default")
    assert a == b


def test_bonus_is_capped_at_one() -> None:
    cfg = _ff().model_copy(update={"hazard_uplift": 5.0})
    assert _bonus(cfg=cfg, flood_hazard_norm=1.0, coastal_surge_norm=1.0) == 1.0


def _landslide(flood_hazard_norm: float | None, rain_72h_mm: float | None) -> CellFeatureBundle:
    return CellFeatureBundle(
        aoi_id="aoi",
        cell_id="c",
        static=StaticFactors(cell_id="c", flood_hazard_norm=flood_hazard_norm),
        dynamic=DynamicInputs(
            valuation_time=NOW,
            rainfall=RainfallSeries(),
            flood_forecast_rain_72h_mm=rain_72h_mm,
        ),
    )


def test_engine_adds_the_bonus_to_h() -> None:
    engine = MultiFactorScoringEngine()
    quiet = engine.score(_landslide(0.5, None))
    assert quiet.breakdown.h == pytest.approx(0.5)
    wet = engine.score(_landslide(0.5, 150.0))
    expected = min(1.0, 0.5 + _bonus(rain_72h_mm=150.0))
    assert wet.breakdown.h == pytest.approx(expected, abs=1e-15)
    assert wet.score > quiet.score
    # No static hazard, no uplift: the forecast alone does not invent H.
    assert engine.score(_landslide(None, 150.0)).breakdown.h == 0.0


# --------------------------------------------------------------------------- rarity_trigger


RARITA = RaritaBlock(from_years=2.0, full_years=20.0)


def test_rarity_is_zero_up_to_from_years_and_one_from_full_years() -> None:
    assert rarity_trigger(1.0, RARITA) == 0.0
    assert rarity_trigger(2.0, RARITA) == 0.0
    assert rarity_trigger(20.0, RARITA) == 1.0
    assert rarity_trigger(100.0, RARITA) == 1.0


def test_rarity_is_logarithmic_in_between() -> None:
    # The geometric mean of 2 and 20 sits halfway on a log scale.
    assert rarity_trigger(math.sqrt(40.0), RARITA) == pytest.approx(0.5)
    xs = [2.5, 4.0, 8.0, 12.0, 19.0]
    ys = [rarity_trigger(x, RARITA) for x in xs]
    assert ys == sorted(ys)
    assert all(0.0 < y < 1.0 for y in ys)


def _flood_t() -> FloodThresholds:
    t = load_hazard_thresholds(HazardType.FLOOD)
    assert isinstance(t, FloodThresholds)
    return t


def _with_observed(t: FloodThresholds, **update: object) -> FloodThresholds:
    oss = t.pluvial.observed
    assert oss is not None
    pluvial = t.pluvial.model_copy(update={"observed": oss.model_copy(update=update)})
    return t.model_copy(update={"pluvial": pluvial})


def _flood(**dyn: object) -> CellFeatureBundle:
    return CellFeatureBundle(
        aoi_id="aoi",
        cell_id="c",
        static=StaticFactors(cell_id="c", flood_hazard_norm=0.8),
        dynamic=DynamicInputs(valuation_time=NOW, soil_moisture_0_7=0.35, **dyn),  # type: ignore[arg-type]
    )


def test_engine_takes_the_larger_of_rain_and_rarity() -> None:
    t = _flood_t()
    assert t.pluvial.observed is not None and t.pluvial.observed.rarity is not None
    engine = FloodScoringEngine(t)
    base = engine.score(_flood(flood_forecast_rain_72h_mm=50.0)).breakdown.pluvial
    assert 0.0 < base < 1.0
    rare = engine.score(_flood(flood_forecast_rain_72h_mm=50.0, flood_rain_observed_years=20.0))
    assert rare.breakdown.pluvial == 1.0
    # A common rain never lowers the trigger from the millimetres.
    common = engine.score(_flood(flood_forecast_rain_72h_mm=50.0, flood_rain_observed_years=1.5))
    assert common.breakdown.pluvial == base


def test_rarity_is_ignored_without_its_block() -> None:
    engine = FloodScoringEngine(_with_observed(_flood_t(), rarity=None))
    base = engine.score(_flood(flood_forecast_rain_72h_mm=50.0))
    rare = engine.score(_flood(flood_forecast_rain_72h_mm=50.0, flood_rain_observed_years=20.0))
    assert rare.score == base.score
    assert rare.breakdown.pluvial == base.breakdown.pluvial


# --------------------------------------------------------------------------- nowcast merge


NOWCAST = NowcastBlock(minutes=60, max_age_minutes=15)


def test_nowcast_is_ignored_while_its_block_is_off() -> None:
    t = _flood_t()
    assert t.pluvial.observed is not None and t.pluvial.observed.nowcast is None
    engine = FloodScoringEngine(t)
    kw = {
        "flood_forecast_rain_72h_mm": 30.0,
        "flood_rain_observed_mm": 30.0,
        "flood_rain_head_mm": 10.0,
    }
    without = engine.score(_flood(**kw))
    with_ahead = engine.score(_flood(**kw, flood_rain_ahead_mm=50.0))
    assert with_ahead.score == without.score


def test_nowcast_replaces_the_forecast_head_when_larger() -> None:
    engine = FloodScoringEngine(_with_observed(_flood_t(), nowcast=NOWCAST))
    merged = engine.score(
        _flood(
            flood_forecast_rain_72h_mm=30.0,
            flood_rain_observed_mm=30.0,
            flood_rain_head_mm=10.0,
            flood_rain_ahead_mm=30.0,
        )
    )
    # observed 30 + max(head 10, ahead 30) = 60 mm, the same as 60 mm forecast.
    same = engine.score(_flood(flood_forecast_rain_72h_mm=60.0))
    assert merged.breakdown.pluvial == same.breakdown.pluvial
    assert merged.score == same.score


def test_nowcast_never_lowers_the_forecast_head() -> None:
    engine = FloodScoringEngine(_with_observed(_flood_t(), nowcast=NOWCAST))
    kw = {
        "flood_forecast_rain_72h_mm": 30.0,
        "flood_rain_observed_mm": 30.0,
        "flood_rain_head_mm": 25.0,
    }
    head_only = engine.score(_flood(**kw))
    small_nowcast = engine.score(_flood(**kw, flood_rain_ahead_mm=5.0))
    assert small_nowcast.score == head_only.score
    # observed 30 + head 25 = 55 mm.
    assert head_only.breakdown.pluvial == (
        engine.score(_flood(flood_forecast_rain_72h_mm=55.0)).breakdown.pluvial
    )


def test_nowcast_needs_the_observed_rain() -> None:
    engine = FloodScoringEngine(_with_observed(_flood_t(), nowcast=NOWCAST))
    base = engine.score(_flood(flood_forecast_rain_72h_mm=30.0))
    ahead = engine.score(_flood(flood_forecast_rain_72h_mm=30.0, flood_rain_ahead_mm=80.0))
    assert ahead.score == base.score


def test_the_merge_never_goes_below_the_whole_window_forecast() -> None:
    engine = FloodScoringEngine(_with_observed(_flood_t(), nowcast=NOWCAST))
    merged = engine.score(
        _flood(
            flood_forecast_rain_72h_mm=90.0,
            flood_rain_observed_mm=10.0,
            flood_rain_ahead_mm=20.0,
        )
    )
    assert merged.score == engine.score(_flood(flood_forecast_rain_72h_mm=90.0)).score


# --------------------------------------------------------------------------- remainder with a gap


@pytest.mark.parametrize("nowcast", [None, NOWCAST])
def test_low_observed_without_the_remainder_is_not_measured(nowcast: NowcastBlock | None) -> None:
    # Limen #990: an hour missing in the remainder makes both the window and
    # the remainder None. Below the threshold the observed rain (or plus the
    # next minutes of nowcast) is a partial total that could only reassure.
    t = _with_observed(_flood_t(), nowcast=nowcast)
    engine = FloodScoringEngine(t)
    sotto = t.pluvial.threshold_mm * 0.9
    gap = engine.score(_flood(flood_rain_observed_mm=sotto, flood_rain_ahead_mm=20.0))
    assert gap.breakdown.rain_mm is None
    assert gap.breakdown.rain_lower_bound is False
    assert gap.breakdown.pluvial == 0.0
    assert not gap.breakdown.measured()
    assert gap.breakdown.segnali()["pioggia"] is False
    # The observed rain stays in the breakdown, for the record; the score is the dry one.
    assert gap.breakdown.rain_observed_mm == sotto
    assert gap.score == engine.score(_flood()).score
    assert "rain_lower_bound" not in gap.breakdown.factors_payload()


@pytest.mark.parametrize("nowcast", [None, NOWCAST])
@pytest.mark.parametrize("ratio", [0.0, 2.0])
def test_observed_at_the_threshold_is_a_measured_lower_bound(
    nowcast: NowcastBlock | None, ratio: float
) -> None:
    # Limen #713: a downpour the radar really measured is never lost, Open-Meteo
    # down or not. The observed rain is a lower bound: the window had at least that.
    t = _with_observed(_flood_t(), nowcast=nowcast)
    engine = FloodScoringEngine(t)
    oltre = t.pluvial.threshold_mm * 2.0
    ahead = 20.0 if nowcast is not None else 0.0
    got = engine.score(
        _flood(
            flood_rain_observed_mm=oltre,
            flood_rain_ahead_mm=20.0,
            river_discharge_ratio=ratio,
        )
    )
    b = got.breakdown
    assert b.rain_mm == oltre + ahead
    assert b.rain_lower_bound is True
    assert b.measured()
    assert b.segnali()["pioggia"] is True
    assert b.factors_payload()["rain_lower_bound"] is True
    # The trigger is the one the same millimetres give as a whole-window reading.
    same = engine.score(
        _flood(flood_forecast_rain_72h_mm=oltre + ahead, river_discharge_ratio=ratio)
    )
    assert b.pluvial == same.breakdown.pluvial > 0.0
    assert got.score == same.score
    # Exactly at the threshold it already counts.
    soglia = engine.score(_flood(flood_rain_observed_mm=t.pluvial.threshold_mm))
    assert soglia.breakdown.measured() and soglia.breakdown.rain_lower_bound


def test_low_observed_without_the_remainder_keeps_the_river() -> None:
    t = _flood_t()
    engine = FloodScoringEngine(t)
    sotto = t.pluvial.threshold_mm * 0.5
    gap = engine.score(_flood(flood_rain_observed_mm=sotto, river_discharge_ratio=1.0))
    assert gap.breakdown.rain_mm is None
    assert gap.breakdown.measured()
    assert gap.breakdown.segnali()["pioggia"] is False
    assert gap.breakdown.segnali()["portata"] is True


def test_the_lower_bound_flag_round_trips() -> None:
    t = _flood_t()
    b = (
        FloodScoringEngine(t)
        .score(_flood(flood_rain_observed_mm=t.pluvial.threshold_mm * 2.0))
        .breakdown
    )
    assert type(b).from_factors(b.factors_payload()) == b


@pytest.mark.parametrize("nowcast", [None, NOWCAST])
def test_complete_readings_are_unchanged(nowcast: NowcastBlock | None) -> None:
    # The merge as it was before the gap rule: max(window, observed + remainder).
    engine = FloodScoringEngine(_with_observed(_flood_t(), nowcast=nowcast))
    ahead = 30.0 if nowcast is not None else 0.0
    cases: list[dict[str, float]] = [
        {"flood_rain_observed_mm": 30.0, "flood_rain_head_mm": 10.0},
        {"flood_forecast_rain_72h_mm": 20.0, "flood_rain_observed_mm": 30.0},
        {
            "flood_forecast_rain_72h_mm": 20.0,
            "flood_rain_observed_mm": 30.0,
            "flood_rain_head_mm": 10.0,
            "flood_rain_ahead_mm": 30.0,
        },
        {"flood_forecast_rain_72h_mm": 90.0, "flood_rain_observed_mm": 10.0},
    ]
    for kw in cases:
        got = engine.score(_flood(**kw))
        resto = max(
            kw.get("flood_rain_head_mm", 0.0), ahead if "flood_rain_ahead_mm" in kw else 0.0
        )
        rain = max(kw.get("flood_forecast_rain_72h_mm", 0.0), kw["flood_rain_observed_mm"] + resto)
        assert got.breakdown.rain_mm == rain
        assert got == engine.score(_flood(**{**kw, "flood_forecast_rain_72h_mm": rain}))
        assert got.breakdown.measured()
        assert got.breakdown.rain_lower_bound is False
        assert "rain_lower_bound" not in got.breakdown.factors_payload()

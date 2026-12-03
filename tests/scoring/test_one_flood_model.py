"""One flood model, and how far GloFAS can be trusted on a river (#26).

* the landslide H reads the flood engine with ``flood_forecast.h_source:
  flood_engine``; the default is the formula of before;
* the fluvial branch is discounted when the GloFAS ensemble does not agree
  (``fluvial.ensemble``) and set to 0 on rivers too small to see a flash
  flood (``fluvial.small_rivers``), the pluvial path speaking there. Both off
  by default: the engine of before, the breakdown of before.
"""

from __future__ import annotations

import datetime as dt

import pytest

from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    CellFeatureBundle,
    DynamicInputs,
    FloodBreakdown,
    RainfallSeries,
    StaticFactors,
)
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.flood.engine import FloodScoringEngine
from limen_core.scoring.flood_forecast import flood_engine_bonus, flood_forecast_bonus
from limen_core.scoring.regional_thresholds import (
    FloodThresholds,
    FluvialBlock,
    FluvialEnsembleBlock,
    RegionalThresholds,
    SmallRiversBlock,
    load_hazard_thresholds,
    load_regional_thresholds,
)

NOW = dt.datetime(2026, 10, 1, 12, tzinfo=dt.UTC)


def _flood_t(**fluvial: object) -> FloodThresholds:
    t = load_hazard_thresholds(HazardType.FLOOD)
    assert isinstance(t, FloodThresholds)
    if fluvial:
        t = t.model_copy(update={"fluvial": t.fluvial.model_copy(update=fluvial)})
    return t


def _landslide_t(h_source: str) -> RegionalThresholds:
    t = load_regional_thresholds()
    assert t.flood_forecast is not None
    ff = t.flood_forecast.model_copy(update={"h_source": h_source})
    return t.model_copy(update={"flood_forecast": ff})


def _bundle(hazard: float | None = 0.8, **dyn: object) -> CellFeatureBundle:
    return CellFeatureBundle(
        aoi_id="aoi",
        cell_id="c",
        static=StaticFactors(cell_id="c", flood_hazard_norm=hazard),
        dynamic=DynamicInputs(
            valuation_time=NOW,
            rainfall=RainfallSeries(),
            soil_moisture_0_7=0.35,
            **dyn,  # type: ignore[arg-type]
        ),
    )


# --------------------------------------------------------------------------- defaults


def test_defaults_are_off() -> None:
    t = _flood_t()
    assert t.fluvial.ensemble is None and t.fluvial.small_rivers is None
    ff = load_regional_thresholds().flood_forecast
    assert ff is not None and ff.h_source == "formula"


def test_default_flood_breakdown_is_the_one_of_before() -> None:
    engine = FloodScoringEngine(_flood_t())
    b = engine.score(
        _bundle(
            river_discharge_ratio=6.0,
            river_members_share=0.1,
            river_runs_in_a_row=1,
            river_size="small",
        )
    ).breakdown
    assert b.fluvial_unweighted is None and b.fluvial_hold_back is None
    assert b.segnali_fiume is None
    assert b.segnali() == {"pioggia": False, "portata": True}
    payload = b.factors_payload()
    assert not {"fluvial_unweighted", "fluvial_hold_back", "segnali_fiume"} & payload.keys()
    # The GloFAS inputs are not read: the same score as without them.
    plain = engine.score(_bundle(river_discharge_ratio=6.0))
    assert engine.score(
        _bundle(river_discharge_ratio=6.0, river_members_share=0.1, river_size="small")
    ).score == pytest.approx(plain.score, rel=1e-12)


def test_default_h_is_the_formula() -> None:
    bundle = _bundle(flood_forecast_rain_72h_mm=150.0, river_discharge_ratio=3.0)
    t = load_regional_thresholds()
    assert t.flood_forecast is not None
    expected = flood_forecast_bonus(
        rain_72h_mm=150.0,
        river_discharge_ratio=3.0,
        coastal_surge_norm=None,
        flood_hazard_norm=0.8,
        macroregion="italy_default",
        cfg=t.flood_forecast,
    )
    got = MultiFactorScoringEngine(t).score(
        bundle.model_copy(update={"macroregion": "italy_default"})
    )
    assert got.breakdown.h == pytest.approx(min(1.0, 0.8 + expected), rel=1e-12)


# ------------------------------------------------------------------ H from the flood engine


def test_h_reads_the_flood_engine() -> None:
    t = _landslide_t("flood_engine")
    assert t.flood_forecast is not None
    flood = FloodScoringEngine(_flood_t())
    engine = MultiFactorScoringEngine(t, flood_engine=flood)
    bundle = _bundle(hazard=0.4, flood_forecast_rain_72h_mm=80.0, river_discharge_ratio=3.0)
    flood_score = flood.score(bundle).score
    assert 0.0 < flood_score < 1.0
    h = engine.score(bundle).breakdown.h
    assert h == pytest.approx(0.4 + t.flood_forecast.hazard_uplift * flood_score, rel=1e-12)
    # A dry day: the flood engine says 0, H is the ISPRA class.
    assert engine.score(_bundle(hazard=0.4)).breakdown.h == pytest.approx(0.4, rel=1e-12)
    # No ISPRA class: H stays 0, as with the formula.
    assert engine.score(_bundle(hazard=None, flood_forecast_rain_72h_mm=300.0)).breakdown.h == 0.0


def test_h_from_the_flood_engine_loads_the_calibration_when_not_given() -> None:
    engine = MultiFactorScoringEngine(_landslide_t("flood_engine"))
    given = MultiFactorScoringEngine(
        _landslide_t("flood_engine"), flood_engine=FloodScoringEngine(_flood_t())
    )
    bundle = _bundle(hazard=0.4, flood_forecast_rain_72h_mm=90.0)
    assert engine.score(bundle).breakdown.h == pytest.approx(
        given.score(bundle).breakdown.h, rel=1e-12
    )


def test_flood_engine_bonus_keeps_the_coastal_signal() -> None:
    cfg = load_regional_thresholds().flood_forecast
    assert cfg is not None
    kw = {"flood_hazard_norm": 0.5, "cfg": cfg}
    assert flood_engine_bonus(flood_score=0.0, coastal_surge_norm=None, **kw) == 0.0  # type: ignore[arg-type]
    assert flood_engine_bonus(flood_score=0.0, coastal_surge_norm=0.6, **kw) == pytest.approx(  # type: ignore[arg-type]
        cfg.hazard_uplift * 0.5 * 0.6, rel=1e-12
    )
    assert flood_engine_bonus(flood_score=0.4, coastal_surge_norm=0.2, **kw) == pytest.approx(  # type: ignore[arg-type]
        cfg.hazard_uplift * 0.4, rel=1e-12
    )
    big = cfg.model_copy(update={"hazard_uplift": 5.0})
    assert (
        flood_engine_bonus(flood_score=1.0, coastal_surge_norm=None, flood_hazard_norm=1.0, cfg=big)
        == 1.0
    )
    assert (
        flood_engine_bonus(flood_score=0.5, coastal_surge_norm=1.0, flood_hazard_norm=None, cfg=cfg)
        == 0.0
    )


# --------------------------------------------------------------------------- GloFAS ensemble

ENSEMBLE = FluvialEnsembleBlock(min_share=0.5, min_runs=2, held_back_factor=0.5)


def _fluvial(engine: FloodScoringEngine, **dyn: object) -> FloodBreakdown:
    return engine.score(_bundle(river_discharge_ratio=6.0, **dyn)).breakdown


def test_an_agreeing_ensemble_keeps_the_branch() -> None:
    engine = FloodScoringEngine(_flood_t(ensemble=ENSEMBLE))
    b = _fluvial(engine, river_members_share=0.8, river_runs_in_a_row=3, river_size="large")
    assert b.fluvial == b.fluvial_unweighted
    assert b.fluvial > 0.0
    assert b.fluvial_hold_back == ()
    assert b.segnali_fiume == {"accordo_ensemble": True}
    assert b.segnali()["accordo_ensemble"] is True


@pytest.mark.parametrize(
    ("share", "runs", "reasons"),
    [
        (0.2, 3, ("few_members",)),
        (0.8, 1, ("first_run",)),
        (None, None, ("few_members", "first_run")),
    ],
)
def test_a_weak_ensemble_discounts_the_branch(
    share: float | None, runs: int | None, reasons: tuple[str, ...]
) -> None:
    engine = FloodScoringEngine(_flood_t(ensemble=ENSEMBLE))
    b = _fluvial(engine, river_members_share=share, river_runs_in_a_row=runs)
    assert b.fluvial_unweighted is not None
    assert b.fluvial == pytest.approx(0.5 * b.fluvial_unweighted, rel=1e-12)
    assert b.fluvial_hold_back == reasons
    assert b.segnali_fiume == {"accordo_ensemble": False}
    rel = b.affidabilita()
    assert rel is not None
    assert any("ensemble GloFAS" in r for r in rel.reasons)


# --------------------------------------------------------------------------- small rivers

SMALL = SmallRiversBlock(blind_sizes=["small"])


@pytest.mark.parametrize(
    ("size", "reason"), [("small", "river_blind_to_flash"), ("none", "no_river")]
)
def test_a_blind_river_goes_to_the_pluvial_path(size: str, reason: str) -> None:
    engine = FloodScoringEngine(_flood_t(small_rivers=SMALL))
    rain = {"flood_forecast_rain_72h_mm": 80.0}
    b = engine.score(_bundle(river_discharge_ratio=9.0, river_size=size, **rain))
    assert b.breakdown.fluvial == 0.0
    assert b.breakdown.fluvial_unweighted is not None and b.breakdown.fluvial_unweighted > 0.0
    assert b.breakdown.fluvial_hold_back == (reason,)
    assert b.breakdown.segnali_fiume == {"fiume_visibile": False}
    # The score is the pluvial branch's.
    assert b.score == pytest.approx(
        b.breakdown.pluvial_susceptibility * b.breakdown.pluvial  # type: ignore[operator]
        if b.breakdown.pluvial_susceptibility is not None
        else b.breakdown.susceptibility * b.breakdown.pluvial,
        rel=1e-12,
    )


def test_a_large_river_speaks_and_an_unknown_size_is_flagged() -> None:
    engine = FloodScoringEngine(_flood_t(small_rivers=SMALL))
    large = _fluvial(engine, river_size="large")
    assert large.fluvial == large.fluvial_unweighted and large.fluvial > 0.0
    assert large.segnali_fiume == {"fiume_visibile": True}
    unknown = _fluvial(engine)
    assert unknown.fluvial == unknown.fluvial_unweighted
    assert unknown.fluvial_hold_back == ()
    assert unknown.segnali_fiume == {"fiume_visibile": False}


def test_both_blocks_and_the_payload_round_trip() -> None:
    engine = FloodScoringEngine(_flood_t(ensemble=ENSEMBLE, small_rivers=SMALL))
    b = _fluvial(engine, river_members_share=0.1, river_runs_in_a_row=1, river_size="small")
    assert b.fluvial == 0.0
    assert b.fluvial_hold_back == ("river_blind_to_flash", "few_members", "first_run")
    assert b.segnali_fiume == {"fiume_visibile": False, "accordo_ensemble": False}
    payload = b.factors_payload()
    assert payload["fluvial_hold_back"] == b.fluvial_hold_back
    json_like = {**payload, "fluvial_hold_back": list(payload["fluvial_hold_back"])}
    assert FloodBreakdown.from_factors(json_like) == FloodBreakdown.from_factors(payload)
    assert FloodBreakdown.from_factors(json_like).segnali() == b.segnali()


def test_the_blocks_validate_from_yaml_shapes() -> None:
    raw = _flood_t().fluvial.model_dump()
    raw["ensemble"] = {"min_share": 0.5, "min_runs": 2, "held_back_factor": 0.5}
    raw["small_rivers"] = {"blind_sizes": ["small"]}
    block = FluvialBlock.model_validate(raw)
    assert block.small_rivers is not None and block.small_rivers.blind_sizes == ["small"]

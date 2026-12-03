"""How far to believe the PGA of the seismic factor (#27).

A ShakeMap is ``automatic`` until reviewed and says how uncertain it is
(``STDPGA``); an event with no map can have a model's estimate. By default a
reviewed or automatic map counts as it did and an estimate does not count;
``automatic_maps`` and ``estimates`` discount them. Where the PGA of E comes
from is always said, as a signal.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from ingv_shakemap.estimate import estimate_pga
from ingv_shakemap.events import Event
from ingv_shakemap.trust import PgaValue

from limen_core.models.risk import (
    SEISMIC_SIGNALS,
    CellFeatureBundle,
    DynamicInputs,
    RainfallSample,
    RainfallSeries,
    SeismicHistoryEvent,
    StaticFactors,
)
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.regional_thresholds import (
    PgaDiscountBlock,
    SeismicBlock,
    load_regional_thresholds,
)
from limen_core.seismic import (
    PgaDiscount,
    SeismicParams,
    Shaking,
    ThresholdMemory,
    counted_pga,
    decayed_pga,
    pga_source,
    rain_threshold_reduction,
    shaking_from,
    strongest_source,
)

NOW = datetime(2026, 11, 28, 12, tzinfo=UTC)
PARAMS = SeismicParams(
    tau_days=2.0,
    min_magnitude=4.0,
    lookback_days=7,
    pga_threshold_g=0.1,
    pga_scale_g=0.03,
    pga_min_g=0.02,
)
DISCOUNT = PgaDiscount(sigma_z=1.0, factor_without_sigma=0.5)
MEMORY = ThresholdMemory(max_reduction=0.3, memory_days=90.0, lookback_days=365)


def quake(
    pga_g: float = 0.2,
    *,
    sigma: float | None = None,
    status: str | None = None,
    estimated: bool = False,
    days_ago: float = 1.0,
) -> Shaking:
    return Shaking(
        NOW - timedelta(days=days_ago),
        5.5,
        pga_g,
        sigma_ln_pga=sigma,
        map_status=status,
        estimated=estimated,
    )


# --------------------------------------------------------------------------- the pure functions


def test_the_source_of_a_pga() -> None:
    assert pga_source(quake()) is None
    assert pga_source(quake(status="automatic")) == "automatic"
    assert pga_source(quake(status="AUTOMATIC")) == "automatic"
    assert pga_source(quake(status="RELEASED")) == "reviewed"
    assert pga_source(quake(status="reviewed")) == "reviewed"
    assert pga_source(quake(status="automatic", estimated=True)) == "estimated"


def test_by_default_maps_count_as_before_and_estimates_do_not() -> None:
    plain = decayed_pga([quake()], as_of=NOW, params=PARAMS)
    for event in (quake(status="reviewed", sigma=0.5), quake(status="automatic", sigma=0.5)):
        assert decayed_pga([event], as_of=NOW, params=PARAMS) == plain
    assert decayed_pga([quake(estimated=True, sigma=0.776)], as_of=NOW, params=PARAMS) == 0.0
    assert counted_pga(quake(estimated=True), params=PARAMS) is None
    assert (
        rain_threshold_reduction(
            [quake(estimated=True, sigma=0.776)], as_of=NOW, params=PARAMS, memory=MEMORY
        )
        == 0.0
    )


def test_an_automatic_map_is_discounted_when_asked() -> None:
    params = replace(PARAMS, automatic_maps=DISCOUNT)
    with_sigma = quake(status="automatic", sigma=0.55)
    assert counted_pga(with_sigma, params=params) == pytest.approx(0.2 / math.exp(0.55), rel=1e-12)
    without = quake(status="automatic")
    assert counted_pga(without, params=params) == pytest.approx(0.1, rel=1e-12)
    # A reviewed map, or one of unknown status, is not touched.
    assert counted_pga(quake(status="RELEASED", sigma=0.55), params=params) == 0.2
    assert counted_pga(quake(sigma=0.55), params=params) == 0.2
    # The rain threshold reads the same PGA.
    before = rain_threshold_reduction([with_sigma], as_of=NOW, params=PARAMS, memory=MEMORY)
    after = rain_threshold_reduction([with_sigma], as_of=NOW, params=params, memory=MEMORY)
    assert after < before


def test_an_estimate_counts_when_asked() -> None:
    params = replace(PARAMS, estimates=DISCOUNT)
    event = quake(estimated=True, sigma=0.776)
    expected = 0.2 * math.exp(-0.776) * math.exp(-1.0 / PARAMS.tau_days)
    assert decayed_pga([event], as_of=NOW, params=params) == pytest.approx(expected, rel=1e-12)


def test_the_strongest_event_says_where_its_pga_comes_from() -> None:
    params = replace(PARAMS, estimates=DISCOUNT)
    events = [quake(0.1, status="RELEASED"), quake(0.4, estimated=True, sigma=0.2)]
    assert strongest_source(events, as_of=NOW, params=params) == "estimated"
    # Without `estimates`, the estimate does not count: the map decides.
    assert strongest_source(events, as_of=NOW, params=PARAMS) == "reviewed"
    assert strongest_source([], as_of=NOW, params=PARAMS) is None
    assert strongest_source([quake()], as_of=NOW, params=PARAMS) is None


def test_a_discount_that_makes_no_sense() -> None:
    with pytest.raises(ValueError, match="sigma_z"):
        PgaDiscount(sigma_z=-1.0, factor_without_sigma=0.5)
    with pytest.raises(ValueError, match="factor_without_sigma"):
        PgaDiscount(sigma_z=1.0, factor_without_sigma=0.0)


def test_shaking_from_ingv_shakemap() -> None:
    mapped = PgaValue(pga_g=0.3, sigma_ln_pga=0.5, estimated=False, map_status="automatic")
    s = shaking_from(NOW, 5.0, mapped)
    assert (s.pga_g, s.sigma_ln_pga, s.map_status, s.estimated) == (0.3, 0.5, "automatic", False)
    event = Event(
        id="x",
        time=NOW,
        magnitude=5.5,
        magnitude_type="Mw",
        longitude=13.0,
        latitude=42.0,
        depth_km=10.0,
        place=None,
    )
    estimate = estimate_pga(event, 13.1, 42.0)
    e = shaking_from(NOW, event.magnitude, estimate.value)
    assert e.estimated is True and e.map_status is None
    assert e.sigma_ln_pga == pytest.approx(0.337 * math.log(10.0))
    assert pga_source(e) == "estimated"


# --------------------------------------------------------------------------- the engine

_RAIN = [0.0] * 10 + [2.0, 8.0, 15.0, 22.0, 18.0, 9.0, 4.0, 1.0]


def _bundle(*events: SeismicHistoryEvent) -> CellFeatureBundle:
    start = NOW - timedelta(hours=len(_RAIN))
    return CellFeatureBundle(
        aoi_id="aoi",
        cell_id="c",
        macroregion="italy_default",
        static=StaticFactors(cell_id="c", susc_ispra=0.7, slope_deg=32.0),
        dynamic=DynamicInputs(
            valuation_time=NOW,
            rainfall=RainfallSeries(
                samples=tuple(
                    RainfallSample(timestamp=start + timedelta(hours=i + 1), precipitation_mm=mm)
                    for i, mm in enumerate(_RAIN)
                )
            ),
            api_30_mm=60.0,
            soil_moisture_0_7=0.3,
            seismic_history=events,
        ),
    )


def _event(**kw: object) -> SeismicHistoryEvent:
    return SeismicHistoryEvent(
        event_id="e",
        origin_time=NOW - timedelta(hours=12),
        magnitude=5.8,
        distance_km=10.0,
        pga_g=0.25,
        **kw,  # type: ignore[arg-type]
    )


def _engine(**seismic: object) -> MultiFactorScoringEngine:
    t = load_regional_thresholds()
    if seismic:
        t = t.model_copy(update={"seismic": t.seismic.model_copy(update=seismic)})
    return MultiFactorScoringEngine(t)


def _seismic_signals(score: object) -> dict[str, bool]:
    segnali = score.breakdown.segnali()  # type: ignore[attr-defined]
    return {k: v for k, v in segnali.items() if k in SEISMIC_SIGNALS}


def test_default_scores_do_not_move_and_the_source_is_said() -> None:
    engine = _engine()
    plain = engine.score(_bundle(_event()))
    assert plain.breakdown.e > 0.0
    assert _seismic_signals(plain) == {}
    reviewed = engine.score(_bundle(_event(map_status="RELEASED", sigma_ln_pga=0.4)))
    automatic = engine.score(_bundle(_event(map_status="automatic", sigma_ln_pga=0.4)))
    for other in (reviewed, automatic):
        assert other.score == pytest.approx(plain.score, rel=1e-12)
        assert other.breakdown.e == pytest.approx(plain.breakdown.e, rel=1e-12)
    assert _seismic_signals(reviewed) == {"mappa_rivista": True}
    assert _seismic_signals(automatic) == {"mappa_rivista": False}
    rel = automatic.breakdown.affidabilita()
    assert rel is not None and any("ShakeMap automatica" in r for r in rel.reasons)
    # The factors payload carries the signal; a row of before has none.
    assert automatic.breakdown.factors_payload()["meteo_terms"]["segnali"]["mappa_rivista"] is False


def test_by_default_an_estimate_is_flagged_nowhere_because_it_does_not_count() -> None:
    engine = _engine()
    quiet = engine.score(_bundle())
    estimated = engine.score(_bundle(_event(estimated=True, sigma_ln_pga=0.776)))
    assert estimated.breakdown.e == 0.0
    assert estimated.score == pytest.approx(quiet.score, rel=1e-12)
    assert _seismic_signals(estimated) == {}


def test_options_on_discount_automatic_maps_and_count_estimates() -> None:
    block = PgaDiscountBlock(sigma_z=1.0, factor_without_sigma=0.5)
    engine = _engine(automatic_maps=block, estimates=block)
    default = _engine()
    automatic = _bundle(_event(map_status="automatic", sigma_ln_pga=0.4))
    assert engine.score(automatic).breakdown.e < default.score(automatic).breakdown.e
    reviewed = _bundle(_event(map_status="RELEASED", sigma_ln_pga=0.4))
    assert engine.score(reviewed).score == pytest.approx(default.score(reviewed).score, rel=1e-12)
    est = engine.score(_bundle(_event(estimated=True, sigma_ln_pga=0.776)))
    assert est.breakdown.e > 0.0
    assert _seismic_signals(est) == {"pga_da_mappa": False}
    rel = est.breakdown.affidabilita()
    assert rel is not None and any("stima del modello" in r for r in rel.reasons)


def test_the_blocks_validate_from_yaml_shapes() -> None:
    raw = load_regional_thresholds().seismic.model_dump()
    assert raw["automatic_maps"] is None and raw["estimates"] is None
    raw["automatic_maps"] = {"sigma_z": 1.0, "factor_without_sigma": 0.6}
    raw["estimates"] = {"sigma_z": 1.0, "factor_without_sigma": 1.0}
    block = SeismicBlock.model_validate(raw)
    assert block.automatic_maps is not None and block.automatic_maps.factor_without_sigma == 0.6

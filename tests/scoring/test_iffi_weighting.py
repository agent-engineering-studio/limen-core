"""The IFFI density weighed by how much IFFI surveyed there (#22).

The engine always reports the IFFI stratum of a cell whose bundle carries the
reliability of its municipality; it divides the density by that reliability
only when the calibration asks (``static.iffi_affidabilita.attiva``), off by
default. Without the reliability, or with the option off, every number is
what it was.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from limen_core.backtest import iffi_stratum
from limen_core.iffi import iffi_reliability
from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    CellFeatureBundle,
    ComponentBreakdown,
    DynamicInputs,
    IffiInventario,
    RainfallSample,
    RainfallSeries,
    StaticFactors,
    breakdown_from_factors,
)
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.regional_thresholds import (
    IffiAffidabilitaBlock,
    RegionalThresholds,
    load_regional_thresholds,
)

T = dt.datetime(2026, 10, 15, 12, tzinfo=dt.UTC)
_RAIN = RainfallSeries(
    samples=tuple(
        RainfallSample(timestamp=T - dt.timedelta(hours=23 - i), precipitation_mm=v)
        for i, v in enumerate([0.0] * 18 + [4.0, 9.0, 14.0, 6.0, 2.0, 0.0])
    )
)


def _bundle(
    inventario: IffiInventario | None = None, *, density: float | None = 1.0
) -> CellFeatureBundle:
    return CellFeatureBundle(
        aoi_id="it-sardegna",
        cell_id="c",
        static=StaticFactors(
            cell_id="c", iffi_density_500=density, slope_deg=30.0, pai_class_norm=0.4
        ),
        dynamic=DynamicInputs(valuation_time=T, rainfall=_RAIN, api_30_mm=90.0),
        iffi_inventario=inventario,
    )


def _on(**kw: float) -> RegionalThresholds:
    t = load_regional_thresholds()
    static = t.static.model_copy(
        update={"iffi_affidabilita": IffiAffidabilitaBlock(attiva=True, **kw)}
    )
    return t.model_copy(update={"static": static})


_OFF = MultiFactorScoringEngine()
_ON = MultiFactorScoringEngine(_on())
_THIN = IffiInventario(rispetto_italia=0.12, scarso=True)
_FAIR = IffiInventario(rispetto_italia=0.53, scarso=False)
_RICH = IffiInventario(rispetto_italia=2.4, scarso=False)
_UNKNOWN = IffiInventario(rispetto_italia=None, scarso=False)


def test_the_default_calibration_has_the_option_off() -> None:
    cfg = load_regional_thresholds().static.iffi_affidabilita
    assert cfg is not None and cfg.attiva is False


@pytest.mark.parametrize("inventario", [_THIN, _FAIR, _RICH, _UNKNOWN])
def test_off_the_scores_are_todays_and_the_stratum_is_said(inventario: IffiInventario) -> None:
    before = _OFF.score(_bundle())
    after = _OFF.score(_bundle(inventario))
    assert after.score == pytest.approx(before.score, rel=1e-12)
    assert after.breakdown.s == pytest.approx(before.breakdown.s, rel=1e-12)
    assert after.breakdown.static_terms.iffi_density == before.breakdown.static_terms.iffi_density
    assert after.breakdown.static_terms.iffi_correzione is None
    assert before.breakdown.static_terms.iffi_strato is None
    assert (
        after.breakdown.static_terms.iffi_strato
        == {
            id(_THIN): "thin",
            id(_FAIR): "surveyed",
            id(_RICH): "surveyed",
            id(_UNKNOWN): "surveyed",
        }[id(inventario)]
    )


def test_without_the_reliability_the_option_changes_nothing() -> None:
    before = _OFF.score(_bundle())
    on = _ON.score(_bundle())
    assert on.score == pytest.approx(before.score, rel=1e-12)
    assert on.breakdown.factors_payload() == before.breakdown.factors_payload()
    assert "iffi_strato" not in on.breakdown.factors_payload()["static_terms"]


def test_on_a_thin_inventory_counts_its_landslides_more() -> None:
    sat = load_regional_thresholds().static.iffi_density_saturation
    off = _OFF.score(_bundle(_THIN)).breakdown.static_terms
    on = _ON.score(_bundle(_THIN)).breakdown
    # 0.12 of Italy, floored at `minimo` 0.2: five times the density.
    assert on.static_terms.iffi_correzione == pytest.approx(0.2)
    assert on.static_terms.iffi_density == pytest.approx(min(1.0, 1.0 / 0.2 / sat), rel=1e-12)
    assert off.iffi_density == pytest.approx(1.0 / sat, rel=1e-12)
    fair = _ON.score(_bundle(_FAIR)).breakdown.static_terms
    assert fair.iffi_correzione == pytest.approx(0.53)
    assert fair.iffi_density == pytest.approx(1.0 / 0.53 / sat, rel=1e-12)
    # Only the IFFI term moves: S grows by its weight times the change.
    w = load_regional_thresholds().static.weights.iffi_density
    s_off = _OFF.score(_bundle(_THIN)).breakdown.s
    assert on.s == pytest.approx(s_off + w * (on.static_terms.iffi_density - off.iffi_density))


def test_on_a_rich_or_unmeasured_inventory_the_term_is_todays() -> None:
    off = _OFF.score(_bundle()).breakdown.static_terms.iffi_density
    rich = _ON.score(_bundle(_RICH)).breakdown.static_terms
    assert rich.iffi_correzione == 1.0 and rich.iffi_density == off
    unknown = _ON.score(_bundle(_UNKNOWN)).breakdown.static_terms
    assert unknown.iffi_correzione is None and unknown.iffi_density == off


def test_a_density_not_measured_stays_unknown() -> None:
    st = _ON.score(_bundle(_THIN, density=None)).breakdown.static_terms
    assert st.iffi_density == 0.0 and st.iffi_correzione is None
    assert st.ignoti is not None and "iffi_density" in st.ignoti
    assert st.iffi_strato == "thin"


def test_the_reference_and_the_floor_are_the_calibrations() -> None:
    engine = MultiFactorScoringEngine(_on(riferimento=0.5, minimo=0.5))
    st = engine.score(_bundle(_THIN)).breakdown.static_terms
    assert st.iffi_correzione == pytest.approx(0.5)  # 0.12 / 0.5 = 0.24, floored at 0.5
    st = engine.score(_bundle(_FAIR)).breakdown.static_terms
    assert st.iffi_correzione == 1.0  # 0.53 / 0.5 > 1


def test_the_stratum_round_trips_and_is_said_in_the_reliability() -> None:
    b = _ON.score(_bundle(_THIN)).breakdown
    payload = json.loads(json.dumps(b.factors_payload()))
    assert payload["static_terms"]["iffi_strato"] == "thin"
    assert iffi_stratum(_THIN) == "thin" and iffi_stratum(None) == "unknown"
    back = breakdown_from_factors(HazardType.LANDSLIDE, payload)
    assert isinstance(back, ComponentBreakdown)
    assert back.static_terms == b.static_terms
    rel = b.affidabilita()
    assert rel is not None and any("inventario IFFI scarso" in m for m in rel.reasons)
    old = _OFF.score(_bundle()).breakdown
    plain = old.affidabilita()
    assert plain is not None and not any("IFFI scarso" in m for m in plain.reasons)


def test_the_reliability_of_a_municipality_feeds_the_bundle() -> None:
    # Cagliari (092009): judged by its province, a thin inventory.
    r = iffi_reliability("comuni", "092009")
    assert r is not None
    inv = r.per_bundle()
    assert inv.rispetto_italia == r.provincia_rispetto_italia
    assert inv.scarso is r.inventario_scarso is True
    region = iffi_reliability("regioni", 20)
    assert region is not None
    assert region.per_bundle().rispetto_italia == region.rispetto_italia

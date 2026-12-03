"""#20 — each in-situ reading is normalised against its own scale.

Before #20 a rain gauge reading was divided by ``min_event_mm`` (2 mm), so
any reading of 2 mm or more set the trigger term to 1; a piezometer reading
in kPa was divided by ``api.sigmoid_sigma_mm``, a millimetre of rain. With
the ``sensor_scales`` block the rain is compared with the cell's Caine curve
over the bucket duration, and pore pressure is divided by a scale in kPa.
Without the block the engine keeps the old arithmetic.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from limen_core.models.risk import CellFeatureBundle, DynamicInputs, StaticFactors
from limen_core.models.sensor import SensorFeatures
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.kinematic import compute_kinematic
from limen_core.scoring.regional_thresholds import (
    RegionalThresholds,
    load_regional_thresholds,
)

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


def _bundle(sensor: SensorFeatures, macroregion: str | None = None) -> CellFeatureBundle:
    return CellFeatureBundle(
        aoi_id="aoi",
        cell_id="c-1",
        static=StaticFactors(cell_id="c-1", slope_deg=20.0),
        dynamic=DynamicInputs(valuation_time=NOW, sensor_features=sensor),
        macroregion=macroregion,
    )


def _legacy(t: RegionalThresholds) -> RegionalThresholds:
    return t.model_copy(update={"sensor_scales": None})


def _caine_norm(t: RegionalThresholds, mm: float, macroregion: str | None = None) -> float:
    sensor = SensorFeatures(bucket=NOW, rainfall_mm=mm)
    terms = MultiFactorScoringEngine(t).score(_bundle(sensor, macroregion)).breakdown.meteo_terms
    assert "caine" in terms.measured_overrides
    return terms.caine_norm


def _api_factor(t: RegionalThresholds, kpa: float) -> float:
    sensor = SensorFeatures(bucket=NOW, pore_pressure_kpa=kpa)
    terms = MultiFactorScoringEngine(t).score(_bundle(sensor)).breakdown.meteo_terms
    assert "api" in terms.measured_overrides
    return terms.api_factor


def test_shipped_yaml_declares_sensor_scales_with_units() -> None:
    t = load_regional_thresholds()
    assert t.sensor_scales is not None
    assert t.sensor_scales.rainfall.unit == "mm"
    assert t.sensor_scales.pore_pressure.unit == "kPa"


# ---------------------------------------------------------------------------
# Rain: 2, 20, 80 mm in one hour
# ---------------------------------------------------------------------------
def test_rain_before_saturates_at_two_mm() -> None:
    t = _legacy(load_regional_thresholds())
    assert [_caine_norm(t, mm) for mm in (2.0, 20.0, 80.0)] == [1.0, 1.0, 1.0]


def test_rain_against_caine_curve_does_not_saturate() -> None:
    t = load_regional_thresholds()
    alpha = t.caine.macroregions["italy_default"].alpha  # D = 1 h ⇒ I_thr = alpha
    got = [_caine_norm(t, mm) for mm in (2.0, 20.0, 80.0)]
    # 2 mm/h is below the curve (7.19 mm/h at 1 h); 20 mm/h is 0.44 decades
    # above; 80 mm/h is past one decade and saturates.
    assert got[0] == 0.0
    assert got[1] == pytest.approx(math.log10(20.0 / alpha))
    assert got[1] == pytest.approx(0.4441, abs=1e-4)
    assert got[2] == 1.0
    assert got[0] < got[1] < got[2]


def test_rain_follows_the_cell_macroregion() -> None:
    t = load_regional_thresholds()
    sud = _caine_norm(t, 20.0, "southern_italy")
    nord = _caine_norm(t, 20.0, "northern_italy")
    # The southern curve is higher (alpha 8.754 against 6.400): same rain, less excess.
    assert sud == pytest.approx(math.log10(20.0 / 8.754), abs=1e-6)
    assert sud < nord


def test_rain_bucket_hours_is_the_event_duration() -> None:
    t = load_regional_thresholds()
    assert t.sensor_scales is not None
    tre_ore = t.model_copy(
        update={
            "sensor_scales": t.sensor_scales.model_copy(
                update={
                    "rainfall": t.sensor_scales.rainfall.model_copy(update={"bucket_hours": 3.0})
                }
            )
        }
    )
    mr = t.caine.macroregions["italy_default"]
    soglia = mr.alpha * 3.0 ** (-mr.beta)
    assert _caine_norm(tre_ore, 60.0) == pytest.approx(math.log10(20.0 / soglia))


# ---------------------------------------------------------------------------
# Pore pressure: 5 and 50 kPa
# ---------------------------------------------------------------------------
def test_pore_pressure_against_its_own_kpa_scale() -> None:
    t = load_regional_thresholds()
    assert t.sensor_scales is not None
    assert t.sensor_scales.pore_pressure.scale_kpa == 60.0
    assert _api_factor(t, 5.0) == pytest.approx(5.0 / 60.0)
    assert _api_factor(t, 50.0) == pytest.approx(50.0 / 60.0)
    # Same numbers as before #20 with the shipped YAML (sigma_API = 60 mm).
    legacy = _legacy(t)
    assert _api_factor(legacy, 5.0) == pytest.approx(_api_factor(t, 5.0))
    assert _api_factor(legacy, 50.0) == pytest.approx(_api_factor(t, 50.0))


def test_pore_pressure_no_longer_follows_the_api_sigma() -> None:
    t = load_regional_thresholds()
    sigma_20 = t.model_copy(update={"api": t.api.model_copy(update={"sigmoid_sigma_mm": 20.0})})
    # With its own scale the kPa reading ignores a change to sigma_API (mm).
    assert _api_factor(sigma_20, 5.0) == pytest.approx(5.0 / 60.0)
    assert _api_factor(sigma_20, 50.0) == pytest.approx(50.0 / 60.0)
    # Without the block it still divides kPa by mm.
    legacy = _legacy(sigma_20)
    assert _api_factor(legacy, 5.0) == pytest.approx(0.25)
    assert _api_factor(legacy, 50.0) == 1.0


# ---------------------------------------------------------------------------
# Kinematic: the two 0.8 now come from the YAML
# ---------------------------------------------------------------------------
def test_kinematic_floors_come_from_the_yaml() -> None:
    t = load_regional_thresholds()
    k = t.kinematic
    assert k is not None
    assert k.inverse_velocity_boost == 0.8
    assert k.hard_escalation_floor == 0.8
    fukuzono = SensorFeatures(
        bucket=NOW, velocity_mmd=0.1, inverse_velocity=k.inverse_velocity_alarm / 2
    )
    accel = SensorFeatures(
        bucket=NOW, velocity_mmd=0.1, acceleration_mmd2=k.acceleration_alarm_mmd2
    )
    assert compute_kinematic(fukuzono, kinematic=k)[0] == pytest.approx(0.8)
    assert compute_kinematic(accel, kinematic=k)[0] == pytest.approx(0.8)

    altro = k.model_copy(update={"inverse_velocity_boost": 0.9, "hard_escalation_floor": 0.7})
    assert compute_kinematic(fukuzono, kinematic=altro)[0] == pytest.approx(0.9)
    # Acceleration at the alarm: sigmoid(0) = 0.5, raised to the floor.
    assert compute_kinematic(accel, kinematic=altro)[0] == pytest.approx(0.7)


def test_kinematic_fields_default_to_the_old_constant() -> None:
    t = load_regional_thresholds()
    assert t.kinematic is not None
    dati = t.kinematic.model_dump()
    del dati["inverse_velocity_boost"], dati["hard_escalation_floor"]
    rifatto = type(t.kinematic).model_validate(dati)
    assert rifatto.inverse_velocity_boost == 0.8
    assert rifatto.hard_escalation_floor == 0.8

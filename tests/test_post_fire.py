from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest

from limen_core.post_fire import (
    PostFireParams,
    frp_density,
    frp_severity,
    post_fire_factor,
    severity_multiplier,
)
from tests import limen_reference as limen

BELL = PostFireParams(peak_months=6.0, curve_denominator=72.0, window_months_max=24.0)
SEVERE = PostFireParams(
    peak_months=6.0,
    curve_denominator=72.0,
    window_months_max=24.0,
    severity_floor=0.4,
    frp_floor_mw_per_ha=0.2,
    frp_saturation_mw_per_ha=2.2,
)


def block(params: PostFireParams) -> Any:
    """Limen's PostFireBlock: the same attribute names."""
    return SimpleNamespace(
        peak_months=params.peak_months,
        curve_denominator=params.curve_denominator,
        window_months_max=params.window_months_max,
        severity_floor=params.severity_floor,
        frp_floor_mw_per_ha=params.frp_floor_mw_per_ha,
        frp_saturation_mw_per_ha=params.frp_saturation_mw_per_ha,
    )


def test_the_bell_in_time() -> None:
    assert post_fire_factor(6.0, params=BELL) == 1.0
    assert post_fire_factor(0.0, params=BELL) == pytest.approx(0.6065, abs=1e-4)
    assert post_fire_factor(24.0, params=BELL) > 0.0
    assert post_fire_factor(24.1, params=BELL) == 0.0
    assert post_fire_factor(-0.1, params=BELL) == 0.0
    assert post_fire_factor(None, params=BELL) == 0.0  # no recent fire


def test_the_density_is_power_over_area() -> None:
    assert frp_density(150.0, 100.0) == 1.5
    assert frp_density(None, 100.0) is None  # no detection with a power: not measured
    assert frp_density(0.0, 100.0) == 0.0  # measured, and weak
    with pytest.raises(ValueError, match="area_ha must be > 0"):
        frp_density(150.0, 0.0)


def test_the_severity_is_a_ramp_between_two_anchors() -> None:
    assert frp_severity(0.1, params=SEVERE) == 0.0
    assert frp_severity(1.2, params=SEVERE) == pytest.approx(0.5)
    assert frp_severity(5.0, params=SEVERE) == 1.0
    assert frp_severity(None, params=SEVERE) is None


def test_the_severity_softens_and_never_invents() -> None:
    assert severity_multiplier(None, params=SEVERE) == 1.0  # not measured: the bell as it is
    assert severity_multiplier(0.0, params=SEVERE) == 0.4
    assert severity_multiplier(1.0, params=SEVERE) == 1.0
    assert severity_multiplier(7.0, params=SEVERE) == 1.0  # clamped
    assert post_fire_factor(6.0, params=SEVERE, severity=0.0) == pytest.approx(0.4)
    assert post_fire_factor(6.0, params=SEVERE, severity=None) == 1.0
    # with the neutral defaults the severity is switched off
    assert post_fire_factor(6.0, params=BELL, severity=0.0) == 1.0


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"peak_months": -1.0}, "peak_months must be >= 0"),
        ({"curve_denominator": 0.0}, "curve_denominator must be > 0"),
        ({"severity_floor": 1.5}, r"severity_floor must be in \[0, 1\]"),
        ({"frp_floor_mw_per_ha": -0.1}, "frp_floor_mw_per_ha must be >= 0"),
        ({"frp_floor_mw_per_ha": 3.0}, "must exceed frp_floor_mw_per_ha"),
    ],
)
def test_parameters_that_make_no_sense(bad: dict[str, float], message: str) -> None:
    fields = {"peak_months": 6.0, "curve_denominator": 72.0, "window_months_max": 24.0}
    with pytest.raises(ValueError, match=message):
        PostFireParams(**{**fields, **bad})


def test_the_same_numbers_as_limen() -> None:
    rng = random.Random(20261128)
    for _ in range(400):
        low = rng.uniform(0, 1)
        params = PostFireParams(
            peak_months=rng.uniform(0, 12),
            curve_denominator=rng.uniform(5, 200),
            window_months_max=rng.uniform(6, 36),
            severity_floor=rng.uniform(0, 1),
            frp_floor_mw_per_ha=low,
            frp_saturation_mw_per_ha=low + rng.uniform(0.1, 5),
        )
        theirs = block(params)
        density = rng.choice([None, rng.uniform(0, 8)])
        months = rng.choice([None, rng.uniform(-3, 40)])
        severity = frp_severity(density, params=params)
        assert severity == limen.frp_severity(density, post_fire=theirs)
        assert severity_multiplier(severity, params=params) == limen.severity_multiplier(
            severity, post_fire=theirs
        )
        assert post_fire_factor(months, params=params, severity=severity) == limen.post_fire_factor(
            months, post_fire=theirs, severity=severity
        )

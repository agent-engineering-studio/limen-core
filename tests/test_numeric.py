"""The shared helpers give the same bits as the copies they replaced (#29)."""

from __future__ import annotations

import math
import random

from limen_core import _numeric, seismic
from limen_core.scoring import engine, flood_forecast, kinematic


# The copies as they were, frozen here.
def _old_sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _old_sigmoid_api(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _old_clamp01_engine(x: float) -> float:
    if x != x:
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _old_clamp01_kinematic(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _old_bell(m: float, peak: float, denominator: float) -> float:
    return math.exp(-((m - peak) ** 2) / denominator)


def test_the_modules_use_the_shared_helpers() -> None:
    # getattr: the aliases are private imports, not exports, for mypy.
    assert getattr(seismic, "_sigmoid") is _numeric.sigmoid  # noqa: B009
    assert getattr(flood_forecast, "_sigmoid") is _numeric.sigmoid  # noqa: B009
    assert getattr(kinematic, "_sigmoid") is _numeric.sigmoid  # noqa: B009
    assert getattr(kinematic, "_clamp01") is _numeric.clamp01  # noqa: B009
    assert getattr(engine, "_clamp01") is _numeric.clamp01  # noqa: B009


def test_same_bits_as_the_old_copies() -> None:
    rng = random.Random(29)
    for _ in range(5000):
        z = rng.uniform(-800.0, 800.0)
        assert _numeric.sigmoid(z) == _old_sigmoid(z) == _old_sigmoid_api(z)
        x = rng.uniform(-2.0, 3.0)
        assert _numeric.clamp01(x) == _old_clamp01_engine(x) == _old_clamp01_kinematic(x)
        m, peak, den = rng.uniform(0, 48), rng.uniform(0, 24), rng.uniform(0.1, 200)
        assert _numeric.bell(m, peak=peak, denominator=den) == _old_bell(m, peak, den)
    for edge in (0.0, -0.0, 1.0, 1e-300, -1e-300, 710.0, -710.0, math.inf, -math.inf):
        assert _numeric.sigmoid(edge) == _old_sigmoid(edge)
        assert _numeric.clamp01(edge) == _old_clamp01_engine(edge)


def test_nan_clamps_to_zero() -> None:
    # The engine's rule. The kinematic copy let NaN through; with the shared
    # helper a NaN velocity gives K = 0 instead of NaN (CHANGELOG).
    assert _numeric.clamp01(math.nan) == 0.0

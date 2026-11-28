"""Antecedent Precipitation Index (Kohler & Linsley 1951).

Two related computations:

1. :func:`api_kohler_linsley` — recursive ``API_t = k·API_{t-1} + P_t``
   over an hourly or daily series. Returns the final API value.
2. :func:`api_factor` — converts an API value into a 0..1 "wetness"
   factor through a logistic transform of the standardised anomaly
   against a per-cell, per-month baseline. The σ and the baseline
   fallback come from :class:`ApiBlock`.

Both functions are pure: no I/O, no time-of-day surprises.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from rainfall_thresholds import api_factor as _api_factor
from rainfall_thresholds import api_kohler_linsley as _api_kohler_linsley

from limen_core.scoring.regional_thresholds import ApiBlock


def api_kohler_linsley(
    daily_precip_mm: Iterable[float],
    *,
    decay_k: float,
    initial: float = 0.0,
) -> float:
    """Run the recursive Kohler–Linsley API on a daily-precip iterable.

    ``rainfall_thresholds.api_kohler_linsley``: the same recursion, kept here
    under its old name.
    """
    return _api_kohler_linsley(daily_precip_mm, decay_k=decay_k, initial=initial)


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def api_factor(
    api_30_mm: float | None,
    *,
    api: ApiBlock,
    baseline_mm: float | None = None,
    sigma_mm: float | None = None,
) -> float:
    """Convert API_30 into a 0..1 wetness factor: ``rainfall_thresholds.api_factor``.

    Defaults to **0.5** (the sigmoid centre, "neutral") when no API
    information is available. ``baseline_mm`` / ``sigma_mm`` are the node's
    own month climatology (#357); without them, the national fallback of
    :class:`ApiBlock`.
    """
    return _api_factor(
        api_30_mm,
        fallback_baseline_mm=api.baseline.fallback_mm,
        fallback_sigma_mm=api.sigmoid_sigma_mm,
        sigma_min_mm=api.baseline.sigma_min_mm,
        baseline_mm=baseline_mm,
        sigma_mm=sigma_mm,
    )

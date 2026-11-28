"""After an earthquake: how long a slope stays shaken, and how much less rain it takes.

A ShakeMap gives the peak ground acceleration (PGA, in g) of one earthquake at
one place, and that number does not change with time. What changes is the
slope: for days it is more ready to fail, for months it fails with less rain.
That is a model of the slope, not a reading of the earthquake, so it lives
here and not in the library that reads the ShakeMaps (``ingv-shakemap`` gives
the PGA of an event at a point, and stops there).

Two memories, on purpose:

* :func:`decayed_pga` and :func:`seismic_factor`: the shaking that still
  counts today, fading in days (``tau_days``), turned into a factor from 0 to 1;
* :func:`rain_threshold_reduction`: how much the rain threshold of the place
  is lowered, fading in months (``memory_days``). It uses the shaking of each
  event as it was, not the one already faded in days: the slope stays weak
  long after the ground has stopped moving.

Every constant is a parameter and none has a default: they are calibration,
and calibration belongs to whoever measured it. Pure functions, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

_DAY_S = 86_400.0


@dataclass(frozen=True, slots=True)
class Shaking:
    """One earthquake as one place felt it."""

    origin_time: datetime
    magnitude: float
    #: Peak ground acceleration at the place, in g.
    pga_g: float


@dataclass(frozen=True, slots=True)
class SeismicParams:
    """The calibration of the seismic factor."""

    #: The shaking that counts fades as ``exp(-days / tau_days)``.
    tau_days: float
    #: A smaller earthquake is not counted.
    min_magnitude: float
    #: An older earthquake is not counted.
    lookback_days: float
    #: The PGA at which the sigmoid is at its middle, in g.
    pga_threshold_g: float
    #: How wide the sigmoid is, in g.
    pga_scale_g: float
    #: Below this PGA the factor is 0, in g.
    pga_min_g: float

    def __post_init__(self) -> None:
        for name in ("tau_days", "lookback_days", "pga_threshold_g", "pga_scale_g", "pga_min_g"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")


@dataclass(frozen=True, slots=True)
class ThresholdMemory:
    """How an earthquake lowers the rain threshold, and for how long."""

    #: The most the threshold is lowered, as a share of it: in (0, 1).
    max_reduction: float
    #: The slope recovers as ``exp(-days / memory_days)``.
    memory_days: float
    #: An older earthquake is not counted.
    lookback_days: float

    def __post_init__(self) -> None:
        if not 0.0 < self.max_reduction < 1.0:
            raise ValueError(f"max_reduction must be in (0, 1), got {self.max_reduction}")
        for name in ("memory_days", "lookback_days"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _age_days(event: Shaking, as_of: datetime) -> float:
    return (as_of - event.origin_time).total_seconds() / _DAY_S


def decayed_pga(events: Iterable[Shaking], *, as_of: datetime, params: SeismicParams) -> float:
    """The shaking that still counts at ``as_of``, in g: 0 with no earthquake that counts.

    Each earthquake of at least ``min_magnitude``, not in the future and not
    older than ``lookback_days``, counts for ``pga_g * exp(-days / tau_days)``.
    The answer is the largest of them, not their sum: two earthquakes do not
    shake a place twice as hard as the stronger one did.
    """
    largest = 0.0
    for event in events:
        if event.magnitude < params.min_magnitude:
            continue
        days = _age_days(event, as_of)
        if days < 0 or days > params.lookback_days:
            continue
        largest = max(largest, event.pga_g * math.exp(-days / params.tau_days))
    return largest


def seismic_factor(pga_g: float, *, params: SeismicParams) -> float:
    """A PGA in g as a factor from 0 to 1.

    0 below ``pga_min_g``, then a sigmoid centred on ``pga_threshold_g`` and
    ``pga_scale_g`` wide, rescaled so that it starts from 0 at ``pga_min_g``.
    The bare sigmoid is already 0.27 for a PGA close to nothing: every place
    an earthquake brushed would take a step up.
    """
    if pga_g < params.pga_min_g:
        return 0.0
    z = (pga_g - params.pga_threshold_g) / params.pga_scale_g
    z_min = (params.pga_min_g - params.pga_threshold_g) / params.pga_scale_g
    base = _sigmoid(z_min)
    return max(0.0, (_sigmoid(z) - base) / (1.0 - base))


def seismic(
    events: Iterable[Shaking], *, as_of: datetime, params: SeismicParams
) -> tuple[float, float]:
    """``(decayed PGA in g, seismic factor)`` at ``as_of``."""
    pga = decayed_pga(events, as_of=as_of, params=params)
    return pga, seismic_factor(pga, params=params)


def rain_threshold_reduction(
    events: Iterable[Shaking],
    *,
    as_of: datetime,
    params: SeismicParams,
    memory: ThresholdMemory | None,
) -> float:
    """The share by which the rain threshold of the place is lowered: 0 to ``max_reduction``.

    For each earthquake that counts, :func:`seismic_factor` of its PGA as it
    was, times ``exp(-days / memory_days)``; the largest, times
    ``max_reduction``. Multiply the threshold by one minus this (with
    ``rainfall-thresholds``: ``threshold.scaled(1 - reduction)``). 0 with no
    ``memory``: the rain does not feel the earthquakes.
    """
    if memory is None:
        return 0.0
    largest = 0.0
    for event in events:
        if event.magnitude < params.min_magnitude:
            continue
        days = _age_days(event, as_of)
        if days < 0 or days > memory.lookback_days:
            continue
        weight = seismic_factor(event.pga_g, params=params) * math.exp(-days / memory.memory_days)
        largest = max(largest, weight)
    return memory.max_reduction * largest


__all__ = [
    "SeismicParams",
    "Shaking",
    "ThresholdMemory",
    "decayed_pga",
    "rain_threshold_reduction",
    "seismic",
    "seismic_factor",
]

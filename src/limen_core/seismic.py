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

**How far to believe the PGA (#27).** A ShakeMap is ``automatic`` until a
seismologist reviews it, and says how uncertain each point is (``STDPGA``,
the standard deviation of ln PGA); an event without a map can still have a
PGA estimated by a ground-motion model (``ingv_shakemap.estimate_pga``). A
:class:`Shaking` carries where its PGA comes from, and :class:`PgaDiscount`
says what to make of it: an automatic map, or an estimate, counts at the PGA
``sigma_z`` standard deviations below its value (``pga · exp(-sigma_z * sigma)``;
``sigma_z`` 1 is the low end of the 68 % range), or at ``factor_without_sigma``
of it when no sigma is known. Without a discount for them, an automatic map
counts as a reviewed one and an estimate does not count: what was done before
either existed. A reviewed map, or a PGA of unknown origin, counts as it is.

Every constant is a parameter and none has a default: they are calibration,
and calibration belongs to whoever measured it. Pure functions, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from limen_core._numeric import sigmoid as _sigmoid

_DAY_S = 86_400.0


@dataclass(frozen=True, slots=True)
class Shaking:
    """One earthquake as one place felt it."""

    origin_time: datetime
    magnitude: float
    #: Peak ground acceleration at the place, in g.
    pga_g: float
    #: Standard deviation of ln(PGA) (ShakeMap ``STDPGA``, or the model's); ``None``: not known.
    sigma_ln_pga: float | None = None
    #: The status of the map (``automatic``, ``RELEASED``/``reviewed``); ``None``: not known.
    map_status: str | None = None
    #: True when the PGA is a model's estimate and no map exists.
    estimated: bool = False


#: Where a PGA comes from; ``None`` when the caller did not say.
PgaSource = Literal["reviewed", "automatic", "estimated"]


def pga_source(event: Shaking) -> PgaSource | None:
    """``estimated``, ``automatic`` (an unreviewed map), ``reviewed``; ``None`` not known."""
    if event.estimated:
        return "estimated"
    if event.map_status is None:
        return None
    return "automatic" if event.map_status.strip().lower() == "automatic" else "reviewed"


class _PgaValueLike(Protocol):
    @property
    def pga_g(self) -> float: ...
    @property
    def sigma_ln_pga(self) -> float | None: ...
    @property
    def estimated(self) -> bool: ...
    @property
    def map_status(self) -> str | None: ...


def shaking_from(origin_time: datetime, magnitude: float, value: _PgaValueLike) -> Shaking:
    """A :class:`Shaking` from an ``ingv_shakemap.PgaValue`` (a map's, or an ``Estimate.value``)."""
    return Shaking(
        origin_time,
        magnitude,
        value.pga_g,
        sigma_ln_pga=value.sigma_ln_pga,
        map_status=value.map_status,
        estimated=value.estimated,
    )


@dataclass(frozen=True, slots=True)
class PgaDiscount:
    """How much of a PGA that is not a reviewed map counts (#27)."""

    #: The PGA at this many standard deviations of ln PGA below its value:
    #: ``pga · exp(-sigma_z * sigma)``. 0 is the value itself, 1 the low end of the 68 % range.
    sigma_z: float
    #: Without a sigma, the PGA times this: in (0, 1].
    factor_without_sigma: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma_z) or self.sigma_z < 0:
            raise ValueError(f"sigma_z must be >= 0, got {self.sigma_z}")
        if not 0.0 < self.factor_without_sigma <= 1.0:
            raise ValueError(
                f"factor_without_sigma must be in (0, 1], got {self.factor_without_sigma}"
            )

    def apply(self, pga_g: float, sigma_ln_pga: float | None) -> float:
        if sigma_ln_pga is None or not math.isfinite(sigma_ln_pga) or sigma_ln_pga < 0:
            return pga_g * self.factor_without_sigma
        return pga_g * math.exp(-self.sigma_z * sigma_ln_pga)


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
    #: Automatic maps (#27). ``None``: they count as reviewed ones, as before.
    automatic_maps: PgaDiscount | None = None
    #: Estimated PGAs, no map (#27). ``None``: they do not count, as before.
    estimates: PgaDiscount | None = None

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


def _age_days(event: Shaking, as_of: datetime) -> float:
    return (as_of - event.origin_time).total_seconds() / _DAY_S


def counted_pga(event: Shaking, *, params: SeismicParams) -> float | None:
    """The PGA of ``event`` that counts, in g; ``None`` when it does not count.

    A reviewed map, or a PGA of unknown origin, counts as it is. An automatic
    map counts discounted by ``params.automatic_maps``, as it is without it.
    An estimate counts discounted by ``params.estimates``, not at all without it.
    """
    source = pga_source(event)
    if source == "estimated":
        if params.estimates is None:
            return None
        return params.estimates.apply(event.pga_g, event.sigma_ln_pga)
    if source == "automatic" and params.automatic_maps is not None:
        return params.automatic_maps.apply(event.pga_g, event.sigma_ln_pga)
    return event.pga_g


def _strongest(
    events: Iterable[Shaking], *, as_of: datetime, params: SeismicParams
) -> tuple[float, Shaking | None]:
    largest, which = 0.0, None
    for event in events:
        if event.magnitude < params.min_magnitude:
            continue
        days = _age_days(event, as_of)
        if days < 0 or days > params.lookback_days:
            continue
        pga = counted_pga(event, params=params)
        if pga is None:
            continue
        decayed = pga * math.exp(-days / params.tau_days)
        if which is None or decayed > largest:
            largest, which = max(largest, decayed), event
    return largest, which


def decayed_pga(events: Iterable[Shaking], *, as_of: datetime, params: SeismicParams) -> float:
    """The shaking that still counts at ``as_of``, in g: 0 with no earthquake that counts.

    Each earthquake of at least ``min_magnitude``, not in the future and not
    older than ``lookback_days``, counts for ``pga_g * exp(-days / tau_days)``.
    The answer is the largest of them, not their sum: two earthquakes do not
    shake a place twice as hard as the stronger one did. The PGA of each is
    :func:`counted_pga`'s: as it is for a reviewed map.
    """
    return _strongest(events, as_of=as_of, params=params)[0]


def strongest_source(
    events: Iterable[Shaking], *, as_of: datetime, params: SeismicParams
) -> PgaSource | None:
    """Where the PGA of :func:`decayed_pga` comes from; ``None`` with no event or not known."""
    _pga, event = _strongest(events, as_of=as_of, params=params)
    return None if event is None else pga_source(event)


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
        pga = counted_pga(event, params=params)
        if pga is None:
            continue
        weight = seismic_factor(pga, params=params) * math.exp(-days / memory.memory_days)
        largest = max(largest, weight)
    return memory.max_reduction * largest


__all__ = [
    "PgaDiscount",
    "PgaSource",
    "SeismicParams",
    "Shaking",
    "ThresholdMemory",
    "counted_pga",
    "decayed_pga",
    "pga_source",
    "rain_threshold_reduction",
    "seismic",
    "seismic_factor",
    "shaking_from",
    "strongest_source",
]

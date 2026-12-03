"""After a fire: for how long, and how much, a burnt slope is more ready to fail.

A burnt slope takes in less water for about two years: more runs off, and
shallow slides come with less rain. The amplification is a bell in time,

    F(m) = exp(-(m - peak_months)^2 / curve_denominator)   for 0 <= m <= window_months_max

and 0 outside. **The severity changes how much, not when**: a crown fire and
burnt stubble do not leave the same slope, but the soil recovers on the same
clock. So the severity multiplies the bell and never moves it:

    F(m, severity) = F(m) * (severity_floor + (1 - severity_floor) * severity)

The multiplier is at most 1: the severity can only soften, never invent.

The severity here comes from two sources joined, which is why it lives in this
package: the fire radiative power of the satellite detections inside a burnt
perimeter (``firms-client``: ``total_frp``) over the area of that perimeter
(``effis-client``). :func:`frp_density` is that division; :func:`frp_severity`
turns it into a number from 0 to 1 between two anchors that are calibration.

The **density**, not the total: measured on 2,419 Italian perimeters, the
total power follows the area (correlation 0.63), the density much less (0.26).
The total would say that a large fire is severe by definition.

Not measured stays not measured: ``None`` never becomes 0. A perimeter with no
detection inside is not a weak fire. Pure functions, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

from limen_core._numeric import bell as _bell


@dataclass(frozen=True, slots=True)
class PostFireParams:
    """The calibration of the post-fire factor.

    The three severity fields have neutral defaults: with them the factor is
    the bell alone, as if no severity were known.
    """

    #: Months after the fire at which the bell peaks.
    peak_months: float
    #: The width of the bell (its denominator, in months squared).
    curve_denominator: float
    #: After this many months the factor is 0.
    window_months_max: float
    #: What the weakest fire keeps of the bell: 1 switches the severity off.
    severity_floor: float = 1.0
    #: The density at which the severity is 0, in MW per hectare.
    frp_floor_mw_per_ha: float = 0.0
    #: The density at which the severity is 1, in MW per hectare.
    frp_saturation_mw_per_ha: float = 1.0

    def __post_init__(self) -> None:
        if self.peak_months < 0:
            raise ValueError(f"peak_months must be >= 0, got {self.peak_months}")
        for name in ("curve_denominator", "window_months_max"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if not 0.0 <= self.severity_floor <= 1.0:
            raise ValueError(f"severity_floor must be in [0, 1], got {self.severity_floor}")
        if self.frp_floor_mw_per_ha < 0:
            raise ValueError(f"frp_floor_mw_per_ha must be >= 0, got {self.frp_floor_mw_per_ha}")
        if self.frp_saturation_mw_per_ha <= self.frp_floor_mw_per_ha:
            raise ValueError(
                "frp_saturation_mw_per_ha must exceed frp_floor_mw_per_ha, got "
                f"{self.frp_saturation_mw_per_ha} <= {self.frp_floor_mw_per_ha}"
            )


def frp_density(total_mw: float | None, area_ha: float) -> float | None:
    """Fire radiative power per hectare of a burnt perimeter, in MW/ha.

    ``total_mw`` is the power of the detections inside the perimeter (``None``
    when none carries one: not measured, and the answer is ``None``);
    ``area_ha`` is the area of the perimeter, which must be more than 0.
    """
    if area_ha <= 0:
        raise ValueError(f"area_ha must be > 0, got {area_ha}")
    return None if total_mw is None else total_mw / area_ha


def frp_severity(density_mw_per_ha: float | None, *, params: PostFireParams) -> float | None:
    """The severity of a burn from 0 to 1, from its power density; ``None`` stays ``None``.

    A straight ramp between ``frp_floor_mw_per_ha`` and
    ``frp_saturation_mw_per_ha``.
    """
    if density_mw_per_ha is None:
        return None
    low, high = params.frp_floor_mw_per_ha, params.frp_saturation_mw_per_ha
    if density_mw_per_ha <= low:
        return 0.0
    if density_mw_per_ha >= high:
        return 1.0
    return (density_mw_per_ha - low) / (high - low)


def severity_multiplier(severity: float | None, *, params: PostFireParams) -> float:
    """What the bell is multiplied by: from ``severity_floor`` to 1; 1 when not measured.

    On its own so that it can be shown: whoever sees a factor lower than
    expected can read how much the severity softened it.
    """
    if severity is None:
        return 1.0
    clamped = min(max(severity, 0.0), 1.0)
    return params.severity_floor + (1.0 - params.severity_floor) * clamped


def post_fire_factor(
    months_since_fire: float | None,
    *,
    params: PostFireParams,
    severity: float | None = None,
) -> float:
    """The post-fire factor from 0 to 1; 0 with no recent fire (``None``) or outside the window."""
    if months_since_fire is None:
        return 0.0
    if months_since_fire < 0 or months_since_fire > params.window_months_max:
        return 0.0
    bell = _bell(months_since_fire, peak=params.peak_months, denominator=params.curve_denominator)
    return bell * severity_multiplier(severity, params=params)


__all__ = [
    "PostFireParams",
    "frp_density",
    "frp_severity",
    "post_fire_factor",
    "severity_multiplier",
]

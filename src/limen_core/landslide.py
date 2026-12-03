"""Rain, a threshold and an earthquake, for one place and one instant.

The landslide join. Three libraries each give one piece and none imports the
others: the hourly rain comes from any :class:`rainfall_thresholds.RainSource`
(``dpc_radar.archive.MergingArchive``, ``dpc_radar.history.SriHistory``, a
gauge, a model); the threshold and the event against it from
``rainfall-thresholds``; how much an earthquake lowers the threshold from
:mod:`limen_core.seismic`, on the shaking ``ingv-shakemap`` reads. Here they
meet, for a point and an instant:

* :func:`rain_before`: the hours of rain that ended at or before the instant;
* :func:`assess`: the rainfall event of those hours against the threshold of
  the place, lowered by a recent earthquake and scaled when the rain is radar
  measured against a threshold calibrated on gauges.

**The instant.** Of a dated landslide it is ``ispra_idrogeo.dated.instant_utc``:
its time read as Europe/Rome, or, with no time, the next local midnight after
its day. An hour of rain is the interval that ends at its time stamp, so the
last hour read is the one that ends at the instant, or the last whole hour
before it: an hour that ends after the landslide is never read.

**Not measured is not dry.** An hour the source did not measure is ``None``,
and the assessment says when the event borders on one. Pure functions: the
source is the only thing that reads, and it is the caller's.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from rainfall_thresholds import (
    EventAssessment,
    PowerLawThreshold,
    Rain,
    RainSource,
    event_against_threshold,
    point_series,
)


def last_hour(instant: datetime) -> datetime:
    """The end of the last whole hour of rain at ``instant``: the instant itself on the hour."""
    if instant.tzinfo is None:
        raise ValueError("naive datetime: pass an aware one")
    utc = instant.astimezone(UTC)
    return utc.replace(minute=0, second=0, microsecond=0)


def rain_before(
    source: RainSource,
    point: tuple[float, float],
    instant: datetime,
    *,
    hours: int,
) -> dict[datetime, float | None]:
    """The rain of the ``hours`` hours that ended by ``instant`` at ``point`` (lon, lat), in mm.

    Keys are the ends of the hours, the oldest first. An hour the source does
    not give is ``None``: not measured.
    """
    if hours < 1:
        raise ValueError(f"hours must be at least 1, got {hours}")
    end = last_hour(instant)
    start = end - timedelta(hours=hours)
    given = point_series(source.hourly([point], start, end), 0)
    every = (end - timedelta(hours=h) for h in range(hours - 1, -1, -1))
    return {h: given.get(h) for h in every}


def lowered(threshold: PowerLawThreshold, *, reduction: float) -> PowerLawThreshold:
    """The threshold lowered by ``reduction`` (0 to below 1), as after an earthquake.

    ``reduction`` is :func:`limen_core.seismic.rain_threshold_reduction`; 0
    leaves the threshold as it is.
    """
    if not 0.0 <= reduction < 1.0:
        raise ValueError(f"reduction must be in [0, 1), got {reduction}")
    return threshold if reduction == 0.0 else threshold.scaled(1.0 - reduction)


def assess(
    source: RainSource,
    point: tuple[float, float],
    instant: datetime,
    threshold: PowerLawThreshold,
    *,
    hours: int,
    no_rain_break_hours: int,
    min_event_mm: float,
    seismic_reduction: float = 0.0,
    radar_gauge_factor: float = 1.0,
    choice: str = "latest",
    label: str | None = None,
    rain: Rain | None = None,
) -> EventAssessment | None:
    """The rainfall event before ``instant`` at ``point`` against the threshold of the place.

    The threshold is first lowered by ``seismic_reduction``; then
    ``rainfall-thresholds`` scales it by ``radar_gauge_factor`` (rain from a
    radar against a threshold calibrated on gauges) and finds the event of the
    last ``hours`` hours. ``choice`` is ``"latest"`` (the event that ended
    last) or ``"strongest"``. ``None`` when those hours hold no event.
    ``rain`` is the rain ``source`` measures (#25): rainfall-thresholds then
    refuses a line fitted on another rain (``ValueError``) unless
    ``radar_gauge_factor`` bridges a gauge line. Pass the line of that rain,
    ``rainfall_thresholds.choose_threshold(region, rain=rain).threshold``, and
    no factor. ``None`` checks nothing, as before. Calibration (``hours``,
    ``no_rain_break_hours``, ``min_event_mm``, the factors) is the caller's.
    """
    if choice not in ("latest", "strongest"):
        raise ValueError(f"choice must be 'latest' or 'strongest', got {choice!r}")
    hours_read = rain_before(source, point, instant, hours=hours)
    return event_against_threshold(
        hours_read,
        lowered(threshold, reduction=seismic_reduction),
        no_rain_break_hours=no_rain_break_hours,
        min_event_mm=min_event_mm,
        choice="latest" if choice == "latest" else "strongest",
        source=label,
        radar_gauge_factor=radar_gauge_factor,
        rain=rain,
    )


__all__ = ["assess", "last_hour", "lowered", "rain_before"]

"""Caine I/D rainfall threshold (Caine 1980; Brunetti et al. 2010).

Power law for the empirical rainfall **intensity–duration** triggering
threshold of shallow landslides:

    I_threshold(D) = α · D^(−β)            (I in mm/h, D in hours)

The Limen engine compares the *event* intensity ``I_event`` against
``I_threshold`` for the *event* duration ``D_event``:

    caine_excess = max(0, log(I_event) − log(I_threshold(D_event, region)))

Event detection from an hourly rainfall series follows a Melillo et al.
2018-inspired rule:

* split the series wherever there is a contiguous run of "dry" hours of
  length ``no_rain_break_hours`` or longer;
* keep events whose cumulated precipitation is at least ``min_event_mm``;
* for each event, report ``(I_event = total_mm / duration_h, D_event)``.

The power law and the event reconstruction come from the
``rainfall-thresholds`` package (extracted from Limen, Apache-2.0); the
parameters still come from :class:`RegionalThresholds.caine` — no
hard-coded constants here, and none taken from the package.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta

from rainfall_thresholds import PowerLawThreshold, RainfallEvent, latest_event, strongest_event
from rainfall_thresholds import reconstruct_events as _reconstruct

from limen_core.models.risk import EventoPioggia, RainfallSample, RainfallSeries
from limen_core.scoring.regional_thresholds import (
    CaineBlock,
    CaineMacroregion,
)


def _resolve_region(caine: CaineBlock, macroregion: str) -> CaineMacroregion:
    # An unknown name falls back to the national curve: the engine says so
    # with `curva_regionale` (#21).
    region = caine.macroregions.get(macroregion)
    if region is None:
        return caine.macroregions["italy_default"]
    return region


def curva_regionale(caine: CaineBlock, macroregion: str) -> bool:
    """Whether ``macroregion`` has a curve of its own (#21).

    ``False`` when the curve used is the national ``italy_default``: named
    so, or reached as the fallback of a name ``caine.macroregions`` does not
    define.
    """
    return macroregion != "italy_default" and macroregion in caine.macroregions


def _threshold(caine: CaineBlock, macroregion: str, alpha_factor: float = 1.0) -> PowerLawThreshold:
    region = _resolve_region(caine, macroregion)
    return PowerLawThreshold(alpha=region.alpha * alpha_factor, beta=region.beta)


def soglia(caine: CaineBlock, macroregion: str, alpha_factor: float = 1.0) -> PowerLawThreshold:
    """The Caine curve of ``macroregion`` (``italy_default`` if unknown), α by ``alpha_factor``."""
    return _threshold(caine, macroregion, alpha_factor)


def threshold_intensity_mm_h(
    duration_hours: float,
    *,
    caine: CaineBlock,
    macroregion: str = "italy_default",
) -> float:
    """Return ``I_threshold(D) = α · D^(−β)`` in mm/h."""
    return _threshold(caine, macroregion).intensity(duration_hours)


def reconstruct_events(
    samples: Iterable[RainfallSample],
    *,
    no_rain_break_hours: int,
    min_event_mm: float,
) -> list[RainfallEvent]:
    """Split an hourly rainfall series into discrete events.

    An hour not measured (``None``) is passed on as it is: it adds no rain,
    does not count towards the dry break, and the event counts it in
    ``unmeasured_hours`` (#19).
    """
    return _reconstruct(
        ((s.timestamp, s.precipitation_mm) for s in samples),
        no_rain_break_hours=no_rain_break_hours,
        min_event_mm=min_event_mm,
    )


def caine_excess(
    event: RainfallEvent | None,
    *,
    caine: CaineBlock,
    macroregion: str = "italy_default",
    alpha_factor: float = 1.0,
) -> float:
    """Compute ``max(0, log10(I_event) − log10(I_threshold(D)))``.

    Returns 0 when no event is provided or when the event sits below
    the threshold. Using ``log10`` keeps the magnitude human-friendly
    on the order of "fraction of a decade above the threshold".
    ``alpha_factor`` scales α (a post-earthquake threshold is lower, #441).
    """
    if event is None:
        return 0.0
    excess = _threshold(caine, macroregion, alpha_factor).exceedance(
        event.intensity_mm_h, event.duration_hours
    )
    # -inf (a dry event) goes to zero; a non-finite intensity or duration
    # from a corrupt series is refused by rainfall-thresholds (ValueError).
    return excess if excess > 0.0 else 0.0


def compute_caine(
    rainfall: RainfallSeries,
    *,
    caine: CaineBlock,
    macroregion: str = "italy_default",
    as_of_window: timedelta | None = None,
    alpha_factor: float = 1.0,
) -> tuple[float, RainfallEvent | None]:
    """End-to-end Caine computation for a rainfall series.

    Returns ``(caine_excess, event)``: the last event, or with
    ``event_reconstruction.scelta_evento: piu_forte`` the one furthest above
    the curve. ``as_of_window``, when set,
    restricts event reconstruction to samples within that trailing
    window relative to the latest sample (not to the valuation time).

    The engine does not pass it (#29): the calibration has no value for it,
    and any window would change the score of a series longer than the window
    (with ``scelta_evento: piu_forte`` an older, stronger event drops out).
    The series the engine gets is already cut by whoever assembles the
    bundle; a caller that wants a shorter one passes the window here.
    """
    samples: list[RainfallSample] = list(rainfall.samples)
    if as_of_window is not None and samples:
        latest_ts = samples[-1].timestamp
        cutoff = latest_ts - as_of_window
        samples = [s for s in samples if s.timestamp >= cutoff]

    events = reconstruct_events(
        samples,
        no_rain_break_hours=caine.event_reconstruction.no_rain_break_hours,
        min_event_mm=caine.event_reconstruction.min_event_mm,
    )
    if caine.event_reconstruction.scelta_evento == "piu_forte":
        event = strongest_event(events, _threshold(caine, macroregion, alpha_factor))
    else:
        event = latest_event(events)
    excess = caine_excess(event, caine=caine, macroregion=macroregion, alpha_factor=alpha_factor)
    return excess, event


def compute_against(
    samples: Iterable[RainfallSample],
    threshold: PowerLawThreshold,
    *,
    caine: CaineBlock,
) -> tuple[float, RainfallEvent | None]:
    """:func:`compute_caine` against a line given as it is (#25), not one of ``caine``.

    The events are reconstructed and chosen as ``caine.event_reconstruction``
    says; the excess is in decades above ``threshold``, zero on or below it.
    """
    rec = caine.event_reconstruction
    events = reconstruct_events(
        samples, no_rain_break_hours=rec.no_rain_break_hours, min_event_mm=rec.min_event_mm
    )
    event = (
        strongest_event(events, threshold)
        if rec.scelta_evento == "piu_forte"
        else latest_event(events)
    )
    if event is None:
        return 0.0, None
    excess = threshold.exceedance(event.intensity_mm_h, event.duration_hours)
    return (excess if excess > 0.0 else 0.0), event


def bordi_non_misurati(
    samples: Iterable[RainfallSample], event: RainfallEvent, *, no_rain_break_hours: int
) -> bool:
    """Whether an hour within the dry break around ``event`` is in the series as ``None``.

    The event may have begun earlier or not be over (rainfall-thresholds'
    ``borders_unmeasured``). Only hours the series says are not measured
    count: an hour outside the series is outside the window, not a gap.
    """
    gap = timedelta(hours=no_rain_break_hours)
    return any(
        s.precipitation_mm is None
        and (
            event.start - gap <= s.timestamp < event.start
            or event.end < s.timestamp <= event.end + gap
        )
        for s in samples
    )


def evento_pioggia(
    event: RainfallEvent | None,
    *,
    caine: CaineBlock,
    macroregion: str = "italy_default",
    alpha_factor: float = 1.0,
    bordi_non_misurati: bool = False,
) -> EventoPioggia | None:
    """L'evento con le sue unità e l'intensità di soglia alla sua durata (#678).

    Con le ore non misurate dell'evento e, se ``bordi_non_misurati``, la
    pausa secca intorno non tutta misurata (#19): la cumulata è un minimo.
    """
    return evento_contro(
        event,
        _threshold(caine, macroregion, alpha_factor),
        bordi_non_misurati=bordi_non_misurati,
    )


def evento_contro(
    event: RainfallEvent | None,
    threshold: PowerLawThreshold,
    *,
    bordi_non_misurati: bool = False,
) -> EventoPioggia | None:
    """:func:`evento_pioggia` against a line given as it is (#25)."""
    if event is None or event.duration_hours <= 0:
        return None
    return EventoPioggia(
        durata_h=float(event.duration_hours),
        cumulata_mm=event.total_mm,
        intensita_mm_h=event.intensity_mm_h,
        soglia_mm_h=threshold.intensity(event.duration_hours),
        ore_non_misurate=event.unmeasured_hours,
        bordi_non_misurati=bordi_non_misurati,
    )


__all__ = [
    "RainfallEvent",
    "bordi_non_misurati",
    "caine_excess",
    "compute_against",
    "compute_caine",
    "curva_regionale",
    "evento_contro",
    "evento_pioggia",
    "latest_event",
    "reconstruct_events",
    "soglia",
    "threshold_intensity_mm_h",
]

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from rainfall_thresholds import (
    EventAssessment,
    PowerLawThreshold,
    RainSource,
    choose_threshold,
    event_against_threshold,
)

from limen_core.landslide import assess, last_hour, lowered, rain_before

POINT = (15.78, 37.92)
NIGHT = datetime(2026, 10, 10, 6, tzinfo=UTC)  # Melito: the hours of rain end at 06:00
THRESHOLD = PowerLawThreshold(alpha=8.754, beta=0.6449)  # e-ITALICA T5, southern Italy


class Hourly:
    """A rain source from a dict of hour ends: what MergingArchive.hourly answers."""

    def __init__(self, mm: dict[datetime, float | None]) -> None:
        self.mm = mm
        self.asked: list[tuple[datetime, datetime]] = []

    def hourly(
        self, points: list[tuple[float, float]], start: datetime, end: datetime
    ) -> dict[datetime, list[float | None]]:
        self.asked.append((start, end))
        return {h: [v] for h, v in self.mm.items() if start < h <= end}


def storm() -> Hourly:
    mm = [0.0, 0.0, 47.4, 63.0, 24.6, 6.3, 5.5, 1.7]  # the hours ending 23:00 ... 06:00
    return Hourly({NIGHT - timedelta(hours=7 - k): v for k, v in enumerate(mm)})


def test_it_is_a_rain_source() -> None:
    assert isinstance(storm(), RainSource)


def test_the_last_hour_never_ends_after_the_instant() -> None:
    assert last_hour(NIGHT) == NIGHT
    assert last_hour(NIGHT + timedelta(minutes=59)) == NIGHT
    rome = timezone(timedelta(hours=2))
    assert last_hour(datetime(2026, 10, 10, 8, 30, tzinfo=rome)) == NIGHT
    with pytest.raises(ValueError, match="naive datetime"):
        last_hour(datetime(2026, 10, 10, 6))


def test_the_hours_before_the_instant() -> None:
    source = storm()
    rain = rain_before(source, POINT, NIGHT + timedelta(minutes=30), hours=10)
    hours = list(rain)
    assert hours[0] == NIGHT - timedelta(hours=9) and hours[-1] == NIGHT
    assert rain[NIGHT - timedelta(hours=4)] == 63.0
    assert rain[NIGHT - timedelta(hours=9)] is None  # not given: not measured, not dry
    assert source.asked == [(NIGHT - timedelta(hours=10), NIGHT)]
    with pytest.raises(ValueError, match="hours must be at least 1"):
        rain_before(source, POINT, NIGHT, hours=0)


def test_an_earthquake_lowers_the_threshold() -> None:
    assert lowered(THRESHOLD, reduction=0.0) is THRESHOLD
    assert lowered(THRESHOLD, reduction=0.21).alpha == pytest.approx(8.754 * 0.79)
    with pytest.raises(ValueError, match=r"reduction must be in \[0, 1\)"):
        lowered(THRESHOLD, reduction=1.0)


def test_the_night_of_melito() -> None:
    found = assess(
        storm(),
        POINT,
        NIGHT,
        THRESHOLD,
        hours=8,
        no_rain_break_hours=6,
        min_event_mm=1.0,
        label="CUM3+SRT1",
    )
    assert found is not None
    assert found.event.total_mm == pytest.approx(148.5)
    assert found.ratio > 1  # far above the line
    # the same as rainfall-thresholds on the same hours, with no earthquake
    rain = rain_before(storm(), POINT, NIGHT, hours=8)
    plain = event_against_threshold(
        rain, THRESHOLD, no_rain_break_hours=6, min_event_mm=1.0, source="CUM3+SRT1"
    )
    assert found == plain


def test_an_earthquake_and_a_radar_both_move_the_line() -> None:
    def at(seismic: float = 0.0, radar: float = 1.0) -> EventAssessment | None:
        return assess(
            storm(),
            POINT,
            NIGHT,
            THRESHOLD,
            hours=8,
            no_rain_break_hours=6,
            min_event_mm=1.0,
            seismic_reduction=seismic,
            radar_gauge_factor=radar,
        )

    plain, shaken, radar = at(), at(seismic=0.3), at(radar=0.68)
    assert plain and shaken and radar
    assert shaken.threshold.alpha == pytest.approx(THRESHOLD.alpha * 0.7)
    assert shaken.ratio > plain.ratio and radar.ratio > plain.ratio


def test_no_event_and_a_bad_choice() -> None:
    dry = Hourly({NIGHT - timedelta(hours=h): 0.0 for h in range(10)})
    assert (
        assess(dry, POINT, NIGHT, THRESHOLD, hours=8, no_rain_break_hours=6, min_event_mm=1.0)
        is None
    )
    with pytest.raises(ValueError, match="choice must be"):
        assess(
            dry,
            POINT,
            NIGHT,
            THRESHOLD,
            hours=8,
            no_rain_break_hours=6,
            min_event_mm=1.0,
            choice="any",
        )


def test_radar_rain_reads_against_the_radar_line() -> None:
    # #25: say which rain the source measures, and pass the line of that rain.
    radar_line = choose_threshold("Calabria", rain="radar_sri").threshold
    gauge_line = choose_threshold("Calabria", rain="gauges").threshold

    def at(line: PowerLawThreshold, factor: float = 1.0) -> EventAssessment | None:
        return assess(
            storm(),
            POINT,
            NIGHT,
            line,
            hours=8,
            no_rain_break_hours=6,
            min_event_mm=1.0,
            rain="radar_sri",
            radar_gauge_factor=factor,
        )

    found = at(radar_line)
    assert found is not None and found.threshold == radar_line
    with pytest.raises(ValueError):
        at(gauge_line)  # a gauge line on radar rain, with nothing to bridge it
    assert at(gauge_line, factor=0.68) is not None

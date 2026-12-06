"""The backtest harness: labels, the time split, the cutoff from the train, the report.

Every source is faked at the edge: the adapters take records shaped like the
libraries' own, built here by hand. No test opens a connection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from limen_core.backtest import (
    UNKNOWN,
    Event,
    Labelled,
    Observed,
    Report,
    Sample,
    backtest,
    basin_stratum,
    check,
    detection_events,
    eligibility,
    ems_events,
    ems_observed,
    engine_scorer,
    iffi_stratum,
    label_samples,
    landslide_events,
    measure,
    perimeter_events,
    radar_stratum,
    time_split,
)
from limen_core.models.risk import (
    CellFeatureBundle,
    DynamicInputs,
    RainfallSample,
    RainfallSeries,
    StaticFactors,
)
from limen_core.scoring.engine import MultiFactorScoringEngine
from limen_core.scoring.regional_thresholds import BacktestTargets
from limen_core.wildfire import Detection, Perimeter

T0 = datetime(2024, 10, 1, tzinfo=UTC)
DAY = timedelta(days=1)


def at(days: float) -> datetime:
    return T0 + timedelta(days=days)


def ev(cell: str, days: float, eid: str = "e") -> Event:
    return Event(eid, "landslide", at(days), (cell,), "test")


# --------------------------------------------------------------------------- labels


def test_a_case_is_an_event_in_the_cell_within_the_horizon() -> None:
    samples = [Sample("a", at(0), 1.0), Sample("b", at(0), 2.0), Sample("a", at(5), 3.0)]
    out = label_samples(samples, [ev("a", 0.5, "x"), ev("a", 3, "y")], horizon=DAY)
    assert [x.label for x in out] == [True, False, False]
    assert out[0].lead_hours == pytest.approx(12.0)
    assert out[0].event_id == "x"
    assert out[1].lead_hours is None


def test_an_event_at_the_samples_own_instant_is_not_ahead_of_it() -> None:
    out = label_samples([Sample("a", at(1), 0)], [ev("a", 1)], horizon=DAY)
    assert out[0].label is False


def test_the_first_event_gives_the_lead() -> None:
    out = label_samples(
        [Sample("a", at(0), 0)], [ev("a", 0.75, "late"), ev("a", 0.25, "early")], horizon=DAY
    )
    assert out[0].event_id == "early"
    assert out[0].lead_hours == pytest.approx(6.0)


def test_with_a_mask_a_cell_nobody_looked_at_is_not_a_control() -> None:
    samples = [Sample("a", at(0), 0), Sample("b", at(0), 0), Sample("c", at(0), 0)]
    looked = [Observed("a", at(-1), at(2)), Observed("b", at(0.5), at(2))]
    out = label_samples(samples, [ev("c", 0.5)], horizon=DAY, observed=looked)
    # a: looked over its whole horizon. b: only half of it. c: an event is a fact.
    assert [x.label for x in out] == [False, None, True]


def test_naive_times_and_empty_horizons_are_refused() -> None:
    with pytest.raises(ValueError, match="time zone"):
        label_samples([Sample("a", datetime(2024, 1, 1), 0)], [], horizon=DAY)
    with pytest.raises(ValueError, match="horizon"):
        label_samples([], [], horizon=timedelta(0))


# --------------------------------------------------------------------------- split


def test_the_split_is_by_time_and_embargoes_the_horizon() -> None:
    labelled = [Labelled(Sample("a", at(d), 0), False) for d in (0, 8.5, 9.5, 10, 12)]
    train, test, embargoed = time_split(labelled, split_at=at(10), horizon=DAY)
    assert [x.sample.at for x in train] == [at(0), at(8.5)]
    assert [x.sample.at for x in test] == [at(10), at(12)]
    assert embargoed == 1


# --------------------------------------------------------------------------- measures


def test_measure_counts_alerts_per_hit_and_discrimination() -> None:
    rows = [(0.9, True, 10.0), (0.8, False, None), (0.7, True, 20.0), (0.1, False, None)]
    s = measure("g", rows, cutoff=0.75)
    assert (s.cases, s.controls, s.hits, s.false_alarms) == (2, 2, 1, 1)
    assert s.load == pytest.approx(0.5)
    assert s.hit_rate == pytest.approx(0.5)
    assert s.alerts_per_hit == pytest.approx(2.0)
    assert s.discrimination == pytest.approx(1.0)
    assert s.mean_lead_hours == pytest.approx(10.0)
    assert s.tss == pytest.approx(0.0)
    assert s.auc == pytest.approx(0.75)
    assert s.brier is None
    assert s.reliability == ()


def test_an_empty_group_is_not_measured_not_zero() -> None:
    s = measure("g", [], cutoff=0.5)
    assert s.load is None
    assert s.hit_rate is None
    assert s.auc is None
    assert s.alerts_per_hit is None
    assert s.discrimination is None


def test_probabilities_get_brier_and_reliability() -> None:
    s = measure("g", [(1.0, True, 1.0), (0.0, False, None)], cutoff=0.5, probabilistic=True)
    assert s.brier == pytest.approx(0.0)
    assert [b.count for b in s.reliability] == [1, 1]


# --------------------------------------------------------------------------- backtest


def _scores(xs: Sequence[float | None]) -> Sequence[float | None]:
    return list(xs)


def _world() -> tuple[list[Sample[float | None]], list[Event]]:
    """Ten cells over twenty days: the score is high on the day before an event."""
    samples: list[Sample[float | None]] = []
    events: list[Event] = []
    for d in range(20):
        for c in range(10):
            cell = f"c{c}"
            hit = (d + c) % 7 == 0
            score = 0.9 if hit else 0.05 * (c % 4)
            strata = {"radar": radar_stratum(c % 2 == 0)}
            if c != 9:
                strata["basin"] = basin_stratum(5.0 * 10 ** (c % 3))
            samples.append(Sample(cell, at(d), score, strata))
            if hit:
                lead = 0.125 if c % 2 == 0 else 0.75  # 3 or 18 hours
                events.append(Event(f"{cell}-{d}", "landslide", at(d + lead), (cell,), "t"))
    return samples, events


def test_backtest_chooses_the_cutoff_on_the_train_and_measures_the_test() -> None:
    samples, events = _world()
    report = backtest(
        samples,
        events,
        _scores,
        start=at(0),
        end=at(20),
        split_at=at(10),
        horizon=DAY,
        load=0.15,
    )
    assert report.cutoff_from == "train"
    # 14 train cases at 0.9, then a tie at 0.15 that would exceed the load.
    assert report.train.cases == 14
    assert report.cutoff == pytest.approx(0.9)
    assert report.embargoed == 0
    assert report.train.cases + report.train.controls == 100
    assert report.test.cases + report.test.controls == 100
    assert report.test.hit_rate == pytest.approx(1.0)
    assert report.test.false_alarm_ratio == pytest.approx(0.0)
    assert report.test.auc == pytest.approx(1.0)
    assert report.test.alerts_per_hit == pytest.approx(1.0)
    assert report.test.cases == 14
    # The events of even cells come 3 hours after the sample, of odd ones 18.
    names = [s.name for s in report.by_lead]
    assert names == ["lead 0-6 h", "lead 6-24 h", "lead 24-72 h"]
    assert [s.cases for s in report.by_lead] == [7, 7, 0]
    assert all(s.controls == report.test.controls for s in report.by_lead)
    assert report.by_lead[0].mean_lead_hours == pytest.approx(3.0)
    assert report.by_lead[1].mean_lead_hours == pytest.approx(18.0)
    assert report.by_lead[2].auc is None
    assert set(report.by_stratum) == {"basin", "radar"}
    assert [s.name for s in report.by_stratum["radar"]] == ["radar=no radar", "radar=radar"]
    basin = {s.name: s.cases + s.controls for s in report.by_stratum["basin"]}
    assert basin == {
        "basin=10-100 km2": 30,
        "basin=<10 km2": 30,
        "basin=100-1000 km2": 30,
        f"basin={UNKNOWN}": 10,
    }
    assert report.not_observed == 0
    assert report.not_scored == 0


def test_without_a_train_the_cutoff_is_chosen_on_the_test_and_said() -> None:
    samples, events = _world()
    report = backtest(
        samples, events, _scores, start=at(0), end=at(20), split_at=at(0), horizon=DAY, load=0.1
    )
    assert report.cutoff_from == "test"
    assert report.train.cases + report.train.controls == 0


def test_unscored_and_unobserved_samples_are_counted_apart() -> None:
    samples = [Sample("a", at(0), None), Sample("b", at(0), 0.5), Sample("c", at(0), 0.2)]
    report = backtest(
        samples,
        [ev("b", 0.5)],
        _scores,
        start=at(0),
        end=at(1),
        split_at=at(0),
        horizon=DAY,
        load=0.5,
        observed=[Observed("a", at(-1), at(2)), Observed("b", at(-1), at(2))],
    )
    assert report.not_observed == 1  # c
    assert report.not_scored == 1  # a
    assert report.test.cases == 1


def test_the_period_bounds_the_samples() -> None:
    samples, events = _world()
    report = backtest(
        samples, events, _scores, start=at(5), end=at(15), split_at=at(10), horizon=DAY, load=0.1
    )
    assert report.train.cases + report.train.controls + report.embargoed == 50


@pytest.mark.parametrize(
    "kwargs",
    [
        {"load": 0.0},
        {"load": 1.0},
        {"start": at(5), "end": at(5)},
        {"lead_bands": ((6.0, 6.0),)},
    ],
)
def test_bad_arguments_are_refused(kwargs: dict[str, Any]) -> None:
    args: dict[str, Any] = {
        "start": at(0),
        "end": at(1),
        "split_at": at(0),
        "horizon": DAY,
        "load": 0.1,
    } | kwargs
    with pytest.raises(ValueError):
        backtest([], [], _scores, **args)


def test_a_scorer_that_drops_rows_is_refused() -> None:
    with pytest.raises(ValueError, match="scores for"):
        backtest(
            [Sample("a", at(0), 1.0)],
            [],
            lambda xs: [],
            start=at(0),
            end=at(1),
            split_at=at(0),
            horizon=DAY,
            load=0.1,
        )


def test_check_reads_the_targets_of_a_calibration() -> None:
    samples, events = _world()
    report = backtest(
        samples, events, _scores, start=at(0), end=at(20), split_at=at(10), horizon=DAY, load=0.15
    )
    targets = BacktestTargets(
        hit_rate_min=0.5, far_max=None, lead_time_hours_min=48.0, discriminazione_min=2.0
    )
    assert check(report, targets) == {
        "hit_rate": True,
        "false_alarm_ratio": None,
        "lead_time": False,
        "discrimination": True,
    }


def test_the_landslide_engine_runs_through_the_harness() -> None:
    def bundle(i: int, when: datetime) -> CellFeatureBundle:
        rain = RainfallSeries(
            samples=tuple(
                RainfallSample(timestamp=when - timedelta(hours=h), precipitation_mm=float(i % 4))
                for h in range(1, 25)
            )
        )
        return CellFeatureBundle(
            aoi_id="aoi",
            cell_id=f"c{i}",
            static=StaticFactors(cell_id=f"c{i}", slope_deg=10.0 + i, iffi_density_500=1.0),
            dynamic=DynamicInputs(valuation_time=when, rainfall=rain),
        )

    samples = [Sample(f"c{i}", at(d), bundle(i, at(d))) for d in range(4) for i in range(8)]
    events = [ev("c3", 2.5), ev("c7", 0.5)]
    report = backtest(
        samples,
        events,
        engine_scorer(MultiFactorScoringEngine()),
        start=at(0),
        end=at(4),
        split_at=at(2),
        horizon=DAY,
        load=0.25,
    )
    assert report.not_scored == 0
    assert report.test.cases == 1
    assert report.train.cases == 1
    assert report.test.auc is not None


# --------------------------------------------------------------------------- strata


@dataclass(frozen=True)
class FakeIffi:
    inventario_scarso: bool


def test_strata() -> None:
    assert iffi_stratum(None) == UNKNOWN
    assert iffi_stratum(FakeIffi(True)) == "thin"
    assert iffi_stratum(FakeIffi(False)) == "surveyed"
    assert radar_stratum(None) == UNKNOWN
    assert radar_stratum(False) == "no radar"
    assert basin_stratum(None) == UNKNOWN
    assert basin_stratum(float("nan")) == UNKNOWN
    assert basin_stratum(9.9) == "<10 km2"
    assert basin_stratum(10.0) == "10-100 km2"
    assert basin_stratum(1000.0) == ">=1000 km2"
    with pytest.raises(ValueError, match="edges"):
        basin_stratum(1.0, edges=(10.0, 1.0))


# --------------------------------------------------------------------------- events


@dataclass(frozen=True)
class FakeDated:
    """Shaped like ``ispra_idrogeo.dated.DatedLandslide``."""

    source: str
    id: str
    lon: float | None
    lat: float | None
    start: date
    end: date
    time: str | None
    interval_days: int


@dataclass(frozen=True)
class FakeTrigger:
    label: str
    rain_only: bool


def _cell(lon: float, lat: float) -> str | None:
    return None if lon > 20 else f"{lon:.0f},{lat:.0f}"


def test_landslide_events_keep_the_dated_ones_rain_set_off() -> None:
    day = date(2024, 10, 3)
    found = [
        FakeDated("iffi", "1", 15.0, 40.0, day, day, None, 0),  # rain
        FakeDated("iffi", "2", 15.0, 40.0, day, day, "14:30", 0),  # rain and works
        FakeDated("iffi", "3", 15.0, 40.0, day, day, None, 0),  # earthquake
        FakeDated("iffi", "4", 15.0, 40.0, day, day, None, 0),  # not stated
        FakeDated("eventi", "5", 15.0, 40.0, day, day, None, 0),  # events have no cause
        FakeDated("iffi", "6", 15.0, 40.0, day, date(2024, 10, 9), None, 6),  # too vague
        FakeDated("iffi", "7", None, None, day, day, None, 0),  # no point
        FakeDated("iffi", "8", 25.0, 40.0, day, day, None, 0),  # off the grid
    ]
    triggers = {
        "1": FakeTrigger("rain", True),
        "2": FakeTrigger("rain", False),
        "3": FakeTrigger("earthquake", False),
        "4": FakeTrigger("unknown", False),
        "6": FakeTrigger("rain", True),
        "7": FakeTrigger("rain", True),
        "8": FakeTrigger("rain", True),
    }
    events = landslide_events(found, triggers, cell_of=_cell)
    assert [e.id for e in events] == ["iffi:1", "iffi:2"]
    # The convention of ispra-idrogeo: the end of the day in Rome, or its time.
    assert events[0].at == datetime(2024, 10, 3, 22, tzinfo=UTC)
    assert events[1].at == datetime(2024, 10, 3, 12, 30, tzinfo=UTC)
    assert events[0].cells == ("15,40",)
    assert [e.id for e in landslide_events(found, triggers, cell_of=_cell, rain_only=True)] == [
        "iffi:1"
    ]
    kept = landslide_events(
        found, triggers, cell_of=_cell, keep_unstated=True, instant=lambda _: T0
    )
    assert [e.id for e in kept] == ["iffi:1", "iffi:2", "iffi:4", "eventi:5"]


@dataclass(frozen=True)
class FakeEmsEvent:
    id: str
    event_time: datetime
    geom: Any
    hazard: str


@dataclass(frozen=True)
class FakeMask:
    observed_time: datetime
    geom: Any


def test_ems_events_and_masks() -> None:
    def cells_of(geom: Any) -> list[str]:
        return list(geom)

    events = ems_events(
        [
            FakeEmsEvent("p1", at(1), ["a", "b", "a"], "flood"),
            FakeEmsEvent("p2", at(1), [], "flood"),
        ],
        cells_of=cells_of,
    )
    assert events == [Event("ems:p1", "flood", at(1), ("a", "b"), "copernicus-ems")]
    looked = ems_observed([FakeMask(at(3), ["a", "c"])], cells_of=cells_of, lookback=2 * DAY)
    assert looked == [Observed("a", at(1), at(3)), Observed("c", at(1), at(3))]
    with pytest.raises(ValueError, match="lookback"):
        ems_observed([], cells_of=cells_of, lookback=-DAY)


def test_fire_events_from_perimeters_and_detections() -> None:
    square = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    perimeters = [
        Perimeter("p", square, date(2024, 8, 1), 10.0, "modis"),
        Perimeter("q", square, None, 10.0, "modis"),
    ]
    events = perimeter_events(perimeters, cells_of=lambda g: ["x", "y"])
    assert events == [
        Event(
            "effis:modis:p",
            "fire",
            datetime(2024, 8, 2, tzinfo=UTC),
            ("x", "y"),
            "effis",
            earliest=datetime(2024, 8, 1, tzinfo=UTC),
        )
    ]
    detections = [
        Detection(15.0, 40.0, date(2024, 8, 1), 12.0, 0),
        Detection(15.0, 40.0, date(2024, 8, 1), 12.0, 2),  # not vegetation
        Detection(25.0, 40.0, date(2024, 8, 1), 12.0, 0),  # off the grid
    ]
    seen = detection_events(detections, cell_of=_cell)
    assert len(seen) == 1
    assert seen[0].cells == ("15,40",)
    assert seen[0].at == datetime(2024, 8, 2, tzinfo=UTC)
    assert seen[0].earliest == datetime(2024, 8, 1, tzinfo=UTC)


# --------------------------------------------------------------------------- strict protocol (#62)


def test_strict_never_chooses_the_cutoff_on_the_test() -> None:
    samples, events = _world()
    report = backtest(
        samples,
        events,
        _scores,
        start=at(0),
        end=at(20),
        split_at=at(0),
        horizon=DAY,
        load=0.1,
        strict=True,
    )
    assert report.cutoff_from == "none"
    assert report.cutoff == math.inf
    assert report.test.hits == 0
    e = eligibility(report)
    assert not e.promotable
    assert "independent_cutoff" in e.reasons


def test_strict_budget_is_floor_and_reports_its_denominator() -> None:
    samples, events = _world()
    report = backtest(
        samples,
        events,
        _scores,
        start=at(0),
        end=at(20),
        split_at=at(10),
        horizon=DAY,
        load=0.15,
        strict=True,
    )
    assert report.cutoff_from == "train"
    assert report.budget is not None
    assert (report.budget.n, report.budget.budget, report.budget.unit) == (100, 15, "sample")
    assert report.budget.fired <= report.budget.budget
    assert report.cutoff == pytest.approx(0.9)
    e = eligibility(report)
    assert e.promotable and e.reasons == ()
    assert e.checks == {"strict": True, "independent_cutoff": True, "test_load": True}


def test_eligibility_a_gate_with_no_measure_is_not_a_pass() -> None:
    samples, events = _world()
    report = backtest(
        samples,
        events,
        _scores,
        start=at(0),
        end=at(20),
        split_at=at(10),
        horizon=DAY,
        load=0.15,
        strict=True,
    )
    targets = BacktestTargets(
        hit_rate_min=0.5, far_max=0.2, lead_time_hours_min=48.0, discriminazione_min=None
    )
    e = eligibility(report, targets, min_coverage=0.99)
    assert e.checks["hit_rate"] is True
    assert e.checks["lead_time"] is False
    assert "discrimination" not in e.checks  # not a target, not a gate
    assert e.checks["coverage"] is True
    assert e.reasons == ("lead_time",)


def test_eligibility_test_load_exceeded_and_legacy_report() -> None:
    samples, events = _world()
    legacy = backtest(
        samples, events, _scores, start=at(0), end=at(20), split_at=at(10), horizon=DAY, load=0.15
    )
    e = eligibility(legacy, max_test_load=0.01)
    assert e.checks["strict"] is False
    assert e.checks["test_load"] is False
    assert set(e.reasons) == {"strict", "test_load"}


def test_eligibility_missing_scores_fail_coverage() -> None:
    samples = [Sample("a", at(0), None), Sample("b", at(0), 0.5), Sample("c", at(2), 0.2)]
    report = backtest(
        samples,
        [],
        _scores,
        start=at(0),
        end=at(3),
        split_at=at(1),
        horizon=DAY,
        load=0.5,
        strict=True,
    )
    assert report.not_scored == 1
    e = eligibility(report, min_coverage=0.9)
    assert e.checks["coverage"] is False


# ------------------------------------------------------------ interval-censored events (#63)

ROME = ZoneInfo("Europe/Rome")


def _day_event(cell: str, day: date, *, tz: ZoneInfo = ROME) -> Event:
    """A day-only event: the interval from midnight to midnight, local."""
    first = datetime(day.year, day.month, day.day, tzinfo=tz).astimezone(UTC)
    nxt = day + timedelta(days=1)
    last = datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz).astimezone(UTC)
    return Event(f"{cell}-{day}", "landslide", last, (cell,), "t", earliest=first)


def test_a_forecast_on_the_event_day_is_not_proven_ahead() -> None:
    """18:00 in Rome on the recorded day: before the convention, maybe after the event."""
    e = _day_event("a", date(2024, 10, 3))
    s = Sample("a", datetime(2024, 10, 3, 18, tzinfo=ROME), None)
    [latest] = label_samples([s], [e], horizon=DAY)
    assert latest.label is True and latest.lead_hours == pytest.approx(6.0)
    [interval] = label_samples([s], [e], horizon=DAY, timing="interval")
    assert interval.label is None and interval.ambiguous
    assert interval.lead_hours is None


def test_the_day_before_is_a_guaranteed_case_with_the_lead_it_surely_had() -> None:
    e = _day_event("a", date(2024, 10, 3))
    s = Sample("a", datetime(2024, 10, 2, 12, tzinfo=ROME), None)
    [x] = label_samples([s], [e], horizon=timedelta(hours=48), timing="interval")
    assert x.label is True and not x.ambiguous
    assert x.lead_hours == pytest.approx(12.0)  # to midnight, not to the end of the day
    [old] = label_samples([s], [e], horizon=timedelta(hours=48))
    assert old.lead_hours == pytest.approx(36.0)  # the upper bound


def test_an_interval_past_the_horizon_is_ambiguous_not_a_control() -> None:
    e = _day_event("a", date(2024, 10, 3))
    s = Sample("a", datetime(2024, 10, 2, 12, tzinfo=ROME), None)
    # A 24 h horizon ends at noon of the event day: the event may be inside or after.
    [x] = label_samples([s], [e], horizon=DAY, timing="interval")
    assert x.label is None and x.ambiguous
    # Well before: a control in both modes.
    far = Sample("a", datetime(2024, 9, 20, 12, tzinfo=ROME), None)
    assert label_samples([far], [e], horizon=DAY, timing="interval")[0].label is False


@pytest.mark.parametrize(
    ("day", "hours"),
    [(date(2024, 3, 31), 23), (date(2024, 10, 27), 25), (date(2024, 6, 1), 24)],
)
def test_daylight_saving_days_have_their_own_length(day: date, hours: int) -> None:
    e = _day_event("a", day)
    assert e.earliest is not None
    assert (e.at - e.earliest) == timedelta(hours=hours)
    before = Sample("a", e.earliest - timedelta(minutes=1), None)
    [x] = label_samples([before], [e], horizon=timedelta(hours=hours + 1), timing="interval")
    assert x.label is True and x.lead_hours == pytest.approx(1 / 60)


def test_exact_events_give_the_same_labels_in_both_modes() -> None:
    samples, events = _world()
    a = label_samples(samples, events, horizon=DAY)
    b = label_samples(samples, events, horizon=DAY, timing="interval")
    assert [(x.label, x.lead_hours, x.event_id) for x in a] == [
        (x.label, x.lead_hours, x.event_id) for x in b
    ]
    assert not any(x.ambiguous for x in b)


def test_bad_timings_and_inverted_intervals_are_refused() -> None:
    e = Event("x", "landslide", at(1), ("a",), "t", earliest=at(2))
    with pytest.raises(ValueError, match="earliest"):
        label_samples([Sample("a", at(0), None)], [e], horizon=DAY, timing="interval")
    with pytest.raises(ValueError, match="timing"):
        label_samples([], [], horizon=DAY, timing="exact")  # type: ignore[arg-type]  # the refusal under test


def test_backtest_counts_ambiguous_apart_and_never_as_controls() -> None:
    """Day-only events, samples every 6 h: the conservative report has fewer cases."""
    samples: list[Sample[float | None]] = []
    events: list[Event] = []
    for d in range(20):
        events.append(_day_event("a", date(2024, 1, 1) + timedelta(days=3 * d)))
    for h in range(0, 24 * 60, 6):
        when = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=h)
        samples.append(Sample("a", when, 0.5 + (h % 24) / 100))
    common: dict[str, Any] = {
        "start": datetime(2024, 1, 1, tzinfo=UTC),
        "end": datetime(2024, 3, 1, tzinfo=UTC),
        "split_at": datetime(2024, 1, 31, tzinfo=UTC),
        "horizon": DAY,
        "load": 0.3,
        "strict": True,
    }
    old = backtest(samples, events, _scores, **common)
    new = backtest(samples, events, _scores, timing="interval", **common)
    assert (old.timing, old.ambiguous) == ("latest", 0)
    assert new.timing == "interval" and new.ambiguous > 0

    def total(r: Report) -> int:
        labelled = r.test.cases + r.test.controls + r.train.cases + r.train.controls
        return labelled + r.embargoed + r.not_scored + r.not_observed + r.ambiguous

    assert total(new) == total(old) == len(samples)
    assert new.test.cases <= old.test.cases
    assert new.test.controls <= old.test.controls

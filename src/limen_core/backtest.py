"""A backtest for every engine: scores against labelled events, split by time.

:mod:`limen_core.verification` has the measures (AUC, TSS, CSI, Brier,
reliability, the cutoff at an alert load); this module applies them to what
an engine said over a period, against the events that happened after it.

The pieces, in the order a backtest uses them:

* **What the engine is given:** a :class:`Sample` is one cell at one instant
  with the inputs of the engine (a ``CellFeatureBundle`` for the scoring
  engines, anything for a plain function) and its strata.
  :func:`engine_scorer` scores many of them with a ``ScoringEngine``.
* **What happened:** an :class:`Event` is one landslide, flood or fire, with
  its instant and the cells it touched. The adapters build them from the
  records of the libraries, already read: :func:`landslide_events`
  (``ispra-idrogeo`` dated landslides set off by rain), :func:`ems_events`
  and :func:`ems_observed` (``copernicus-ems`` observed events and the masks
  of where the satellite looked), :func:`perimeter_events` and
  :func:`detection_events` (EFFIS perimeters and FIRMS detections, through
  :mod:`limen_core.wildfire`). Reading the records is the caller's: nothing
  here opens a connection.
* **Labels:** :func:`label_samples` calls a sample a *case* when an event
  hit its cell within ``horizon`` after its instant (with the lead time to
  the first one), a *control* when none did, and *not observed* when the
  events come with an observation mask and nobody looked at the cell: not
  observed is left out, never counted as calm.
* **The split:** :func:`time_split` keeps the train before ``split_at`` and
  the test after it, never at random. A train sample whose horizon reaches
  past ``split_at`` is dropped (embargoed): its label would see the test.
* **The report:** :func:`backtest` scores, labels and splits, fixes the
  cutoff that warns ``load`` of the train samples (so the test pays the
  threshold chosen before it), and measures the test overall, by lead time
  and by stratum (:func:`iffi_stratum`, :func:`radar_stratum`,
  :func:`basin_stratum`, or any the caller writes). :func:`check` reads the
  report against the ``BacktestTargets`` of a calibration file.

Not measured is not zero: a rate with an empty denominator is ``None``, a
sample the engine did not score is counted apart, and nothing reads the
clock (the period and the split are arguments). These are measures, not
alerts: the official warning is the criticality bulletin of the Civil
Protection Department.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol
from zoneinfo import ZoneInfo

from limen_core.verification import (
    BudgetCutoff,
    Contingency,
    ReliabilityBin,
    auc,
    brier,
    cutoff_at_most,
    reliability_bins,
    strict_cutoff,
)
from limen_core.wildfire import VEGETATION_FIRE, Detection, Perimeter

if TYPE_CHECKING:
    from limen_core.models.risk import CellFeatureBundle
    from limen_core.scoring.base import ScoringEngine
    from limen_core.scoring.regional_thresholds import BacktestTargets

#: The lead bands of a report, in hours: ``[lo, hi)``.
DEFAULT_LEAD_BANDS: Final[tuple[tuple[float, float], ...]] = ((0.0, 6.0), (6.0, 24.0), (24.0, 72.0))
#: The edges of :func:`basin_stratum`, in km².
BASIN_EDGES_KM2: Final[tuple[float, ...]] = (10.0, 100.0, 1000.0)
#: The value of a stratum the sample does not state.
UNKNOWN: Final = "unknown"


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class Sample[I]:
    """One cell at one instant: the inputs the engine is given there, and its strata.

    ``at`` is the instant the engine speaks for (the valuation time of a
    bundle): it must carry a time zone. ``strata`` names the groups the
    sample belongs to (``{"iffi": "thin", "radar": "radar"}``); a key it does
    not state is :data:`UNKNOWN` in the report.
    """

    cell_id: str
    at: datetime
    inputs: I
    strata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Event:
    """One event that happened: when, which cells it touched, and where it was read.

    ``at`` is the latest instant the event can have happened (the convention
    of its source: the end of the day when only the day is known).
    ``earliest`` is the first: ``None`` when ``at`` is exact. A day-only record
    is the interval ``[earliest, at]``, and a forecast inside it cannot be
    proven ahead of the event (#63).
    """

    id: str
    hazard: str
    at: datetime
    cells: tuple[str, ...]
    source: str
    earliest: datetime | None = None

    @property
    def first(self) -> datetime:
        """The earliest instant the event can have happened."""
        return self.at if self.earliest is None else self.earliest


#: How :func:`label_samples` reads an event's time. ``"latest"``: at ``at``,
#: the source's convention (an upper bound on the lead; the retrospective
#: use, rain thresholds). ``"interval"``: over ``[first, at]``, so a case is
#: only one the event surely follows (prospective validation).
type Timing = Literal["latest", "interval"]


@dataclass(frozen=True, slots=True)
class Observed:
    """Somebody looked at a cell, and would have seen an event of ``[start, end]`` there."""

    cell_id: str
    start: datetime
    end: datetime


#: Many inputs in, one score each out (``None`` = not scored).
type Scorer[I] = Callable[[Sequence[I]], Sequence[float | None]]


def engine_scorer(engine: ScoringEngine[Any]) -> Scorer[CellFeatureBundle]:
    """A :data:`Scorer` from a scoring engine: its ``score_many``, the score of each bundle."""

    def scores(bundles: Sequence[CellFeatureBundle]) -> Sequence[float | None]:
        return [r.score for r in engine.score_many(bundles)]

    return scores


# --------------------------------------------------------------------------- labels


@dataclass(frozen=True, slots=True)
class Labelled[I]:
    """A sample and what followed it within the horizon."""

    sample: Sample[I]
    #: ``True`` a case, ``False`` a control, ``None`` nobody looked.
    label: bool | None
    #: Hours from the sample to the first event in its cell; ``None`` for no case.
    #: With ``timing="interval"`` the lower bound: from the event's ``first``.
    lead_hours: float | None = None
    event_id: str | None = None
    #: With ``timing="interval"``, the label is ``None`` because an event's
    #: interval only overlaps the horizon: it may or may not be a case.
    ambiguous: bool = False


def _aware(when: datetime, what: str) -> None:
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError(f"{what} must carry a time zone, got {when!r}")


def label_samples[I](
    samples: Iterable[Sample[I]],
    events: Iterable[Event],
    *,
    horizon: timedelta,
    observed: Iterable[Observed] | None = None,
    timing: Timing = "latest",
) -> list[Labelled[I]]:
    """Each sample with its label: an event in its cell in ``(at, at + horizon]``?

    A case takes the first such event and the hours to it. Without
    ``observed`` every other sample is a control: the events are taken as a
    complete inventory (it is a convention, and IFFI is not complete). With
    ``observed`` a sample is a control only when one of its cell's windows
    holds its whole horizon; otherwise it is *not observed* (``None``). An
    event at the sample's own instant is not ahead of it and does not count.

    With ``timing="interval"`` (#63) an event is its interval ``[first, at]``.
    A case is a sample the event surely follows within the horizon
    (``first > s.at`` and ``at <= s.at + horizon``), with the lead from
    ``first``: the lead it surely had. A sample whose horizon an event's
    interval only overlaps is neither: label ``None`` and ``ambiguous``. It is
    never counted as a control. Exact events give the same labels in both
    modes.
    """
    if horizon <= timedelta(0):
        raise ValueError(f"horizon must be positive, got {horizon}")
    if timing not in ("latest", "interval"):
        raise ValueError(f"timing must be 'latest' or 'interval', got {timing!r}")
    by_cell: dict[str, list[tuple[datetime, str]]] = {}
    spans: dict[str, list[tuple[datetime, datetime, str]]] = {}
    for e in events:
        _aware(e.at, f"event {e.id}")
        if e.earliest is not None:
            _aware(e.earliest, f"event {e.id}")
            if e.earliest > e.at:
                raise ValueError(f"event {e.id}: earliest {e.earliest} after at {e.at}")
        for cell in e.cells:
            by_cell.setdefault(cell, []).append((e.at, e.id))
            spans.setdefault(cell, []).append((e.first, e.at, e.id))
    for found in by_cell.values():
        found.sort()
    for found_spans in spans.values():
        found_spans.sort()
    looked: dict[str, list[Observed]] | None = None
    if observed is not None:
        looked = {}
        for o in observed:
            looked.setdefault(o.cell_id, []).append(o)

    out: list[Labelled[I]] = []
    for s in samples:
        _aware(s.at, f"sample {s.cell_id}")
        if timing == "interval":
            end = s.at + horizon
            sure = [
                (first, eid)
                for first, last, eid in spans.get(s.cell_id, ())
                if first > s.at and last <= end
            ]
            if sure:
                first, eid = min(sure)
                out.append(Labelled(s, True, (first - s.at).total_seconds() / 3600.0, eid))
                continue
            if any(last > s.at and first <= end for first, last, _ in spans.get(s.cell_id, ())):
                out.append(Labelled(s, None, ambiguous=True))
                continue
        found = by_cell.get(s.cell_id, [])
        i = bisect.bisect_right(found, s.at, key=lambda pair: pair[0])
        if i < len(found) and found[i][0] <= s.at + horizon:
            when, eid = found[i]
            out.append(Labelled(s, True, (when - s.at).total_seconds() / 3600.0, eid))
            continue
        if looked is None or any(
            o.start <= s.at and s.at + horizon <= o.end for o in looked.get(s.cell_id, ())
        ):
            out.append(Labelled(s, False))
        else:
            out.append(Labelled(s, None))
    return out


def time_split[I](
    labelled: Iterable[Labelled[I]], *, split_at: datetime, horizon: timedelta
) -> tuple[list[Labelled[I]], list[Labelled[I]], int]:
    """The train (before ``split_at``), the test (from it on), and how many were embargoed.

    A train sample must have its whole horizon before ``split_at``: one in
    ``[split_at - horizon, split_at)`` would be labelled with events of the
    test period, and is dropped. Never at random: the test is the future of
    the train.
    """
    _aware(split_at, "split_at")
    train: list[Labelled[I]] = []
    test: list[Labelled[I]] = []
    embargoed = 0
    for x in labelled:
        if x.sample.at >= split_at:
            test.append(x)
        elif x.sample.at + horizon <= split_at:
            train.append(x)
        else:
            embargoed += 1
    return train, test, embargoed


# --------------------------------------------------------------------------- measures


@dataclass(frozen=True, slots=True)
class Scores:
    """The measures of one group of samples at one cutoff."""

    name: str
    cases: int
    controls: int
    #: The chance that a case scores higher than a control.
    auc: float | None
    hits: int
    false_alarms: int
    #: The share of the group warned at the cutoff; ``None`` for an empty group.
    load: float | None
    hit_rate: float | None
    false_alarm_ratio: float | None
    tss: float | None
    csi: float | None
    #: Warnings per event caught; ``None`` with no hit.
    alerts_per_hit: float | None
    #: Hit rate over load: how many times better than chance the warning falls.
    discrimination: float | None
    #: Mean hours from the sample to its event, over the hits.
    mean_lead_hours: float | None
    #: Only when the scores are probabilities; ``None`` otherwise.
    brier: float | None = None
    reliability: tuple[ReliabilityBin, ...] = ()


@dataclass(frozen=True, slots=True)
class _Row:
    score: float
    label: bool
    lead_hours: float | None
    strata: Mapping[str, str]


def measure(
    name: str,
    rows: Sequence[tuple[float, bool, float | None]],
    *,
    cutoff: float,
    probabilistic: bool = False,
) -> Scores:
    """The measures of ``(score, label, lead_hours)`` rows, warning at ``score >= cutoff``.

    ``cutoff`` is ``inf`` when nothing may be warned. With ``probabilistic``
    the scores are read as probabilities and the Brier score and the
    reliability bins are given.
    """
    scores = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    table = Contingency.at(labels, scores, threshold=cutoff)
    warned = table.hits + table.false_alarms
    load = warned / len(rows) if rows else None
    hr = table.hit_rate
    leads = [r[2] for r in rows if r[1] and r[0] >= cutoff and r[2] is not None]
    return Scores(
        name=name,
        cases=sum(labels),
        controls=len(labels) - sum(labels),
        auc=auc(
            (s for s, y in zip(scores, labels, strict=True) if y),
            (s for s, y in zip(scores, labels, strict=True) if not y),
        ),
        hits=table.hits,
        false_alarms=table.false_alarms,
        load=load,
        hit_rate=hr,
        false_alarm_ratio=table.false_alarm_ratio,
        tss=table.tss,
        csi=table.csi,
        alerts_per_hit=warned / table.hits if table.hits else None,
        discrimination=hr / load if hr is not None and load else None,
        mean_lead_hours=sum(leads) / len(leads) if leads else None,
        brier=brier(labels, scores) if probabilistic else None,
        reliability=tuple(reliability_bins(zip(scores, labels, strict=True)))
        if probabilistic
        else (),
    )


@dataclass(frozen=True, slots=True)
class Report:
    """What an engine was worth over a period, on the test after the split."""

    start: datetime
    end: datetime
    split_at: datetime
    horizon: timedelta
    #: The share of samples the cutoff was chosen to warn.
    target_load: float
    #: Warn at ``score >= cutoff``; ``inf`` warns nothing.
    cutoff: float
    #: ``"train"``: chosen before the test. ``"test"``: no train sample had a
    #: score, and the cutoff was chosen on the test itself (in sample): an
    #: exploratory result, never promotable. ``"none"``: strict mode with no
    #: scored train sample, the cutoff is ``inf`` and the test is not evaluable.
    cutoff_from: Literal["train", "test", "none"]
    train: Scores
    test: Scores
    #: The test cases of each lead band against every test control.
    by_lead: tuple[Scores, ...]
    #: For each stratum key, one group per value, in order.
    by_stratum: Mapping[str, tuple[Scores, ...]]
    #: Samples left out: no event and nobody looked.
    not_observed: int
    #: Samples the engine returned no score for.
    not_scored: int
    #: Train samples whose horizon reached past ``split_at``.
    embargoed: int
    #: Built with ``strict=True``: budget ``floor(load * n)``, never on the test.
    strict: bool = False
    #: In strict mode, the budget the cutoff was chosen at, on the train.
    budget: BudgetCutoff | None = None
    #: How event times were read (:data:`Timing`).
    timing: Timing = "latest"
    #: With ``timing="interval"``: samples an event's interval only overlapped.
    ambiguous: int = 0


def _band_name(lo: float, hi: float) -> str:
    return f"lead {lo:g}-{hi:g} h"


def backtest[I](
    samples: Iterable[Sample[I]],
    events: Iterable[Event],
    scorer: Scorer[I],
    *,
    start: datetime,
    end: datetime,
    split_at: datetime,
    horizon: timedelta,
    load: float,
    observed: Iterable[Observed] | None = None,
    lead_bands: Sequence[tuple[float, float]] = DEFAULT_LEAD_BANDS,
    probabilistic: bool = False,
    strict: bool = False,
    timing: Timing = "latest",
) -> Report:
    """Score the samples of ``[start, end)``, label them, split them at ``split_at``, measure.

    The cutoff is the one that warns at most ``load`` of the scored train
    samples (:func:`~limen_core.verification.cutoff_at_most`): the test pays
    a threshold chosen before it, and its own load is reported as it comes.
    ``load`` is the ``carico_riferimento`` of the calibration's
    ``BacktestTargets`` when it has one. Without a scored train sample the
    cutoff is chosen on the test, and :attr:`Report.cutoff_from` says so.

    ``strict=True`` is the protocol of Limen #826: the cutoff is
    :func:`~limen_core.verification.strict_cutoff` on the train (``floor``,
    never above ``load``), and without a scored train sample it is ``inf``
    with ``cutoff_from="none"``: the test is never used to choose it.
    :func:`eligibility` says whether such a report can be promoted.

    ``timing`` is passed to :func:`label_samples`: ``"interval"`` keeps the
    samples an event's interval only overlaps out of both cases and controls,
    and counts them in :attr:`Report.ambiguous`.
    """
    for when, what in ((start, "start"), (end, "end"), (split_at, "split_at")):
        _aware(when, what)
    if not start < end:
        raise ValueError(f"start {start} must be before end {end}")
    if not 0.0 < load < 1.0:
        raise ValueError(f"load must be in (0, 1), got {load}")
    for lo, hi in lead_bands:
        if not 0.0 <= lo < hi:
            raise ValueError(f"lead band ({lo}, {hi}) must have 0 <= lo < hi")

    within = [s for s in samples if start <= s.at < end]
    labelled = label_samples(within, events, horizon=horizon, observed=observed, timing=timing)
    known = [x for x in labelled if x.label is not None]
    ambiguous = sum(x.ambiguous for x in labelled)
    not_observed = len(labelled) - len(known) - ambiguous
    raw = list(scorer([x.sample.inputs for x in known])) if known else []
    if len(raw) != len(known):
        raise ValueError(f"the scorer returned {len(raw)} scores for {len(known)} samples")

    by_sample: dict[int, float] = {}
    for i, value in enumerate(raw):
        if value is not None and math.isfinite(value):
            by_sample[i] = float(value)
    not_scored = len(known) - len(by_sample)
    scored = [(x, by_sample[i]) for i, x in enumerate(known) if i in by_sample]
    train_l, test_l, embargoed = time_split(
        [x for x, _ in scored], split_at=split_at, horizon=horizon
    )
    score_of = {id(x): s for x, s in scored}

    def rows(group: Iterable[Labelled[I]]) -> list[_Row]:
        return [_Row(score_of[id(x)], bool(x.label), x.lead_hours, x.sample.strata) for x in group]

    train, test = rows(train_l), rows(test_l)
    budget: BudgetCutoff | None = None
    cutoff_from: Literal["train", "test", "none"]
    if strict:
        budget = strict_cutoff([[r.score for r in train]], load, unit="sample")
        cutoff, cutoff_from = budget.cutoff, ("train" if train else "none")
    else:
        cutoff_from = "train" if train else "test"
        cutoff = cutoff_at_most([[r.score for r in (train or test)]], load)

    def scores(name: str, group: Sequence[_Row]) -> Scores:
        return measure(
            name,
            [(r.score, r.label, r.lead_hours) for r in group],
            cutoff=cutoff,
            probabilistic=probabilistic,
        )

    controls = [r for r in test if not r.label]
    by_lead = tuple(
        scores(
            _band_name(lo, hi),
            [r for r in test if r.label and r.lead_hours is not None and lo <= r.lead_hours < hi]
            + controls,
        )
        for lo, hi in lead_bands
    )
    keys = sorted({k for r in test for k in r.strata})
    by_stratum = {
        key: tuple(
            scores(f"{key}={value}", [r for r in test if r.strata.get(key, UNKNOWN) == value])
            for value in sorted({r.strata.get(key, UNKNOWN) for r in test})
        )
        for key in keys
    }
    return Report(
        start=start,
        end=end,
        split_at=split_at,
        horizon=horizon,
        target_load=load,
        cutoff=cutoff,
        cutoff_from=cutoff_from,
        train=scores("train", train),
        test=scores("test", test),
        by_lead=by_lead,
        by_stratum=by_stratum,
        not_observed=not_observed,
        not_scored=not_scored,
        embargoed=embargoed,
        strict=strict,
        budget=budget,
        timing=timing,
        ambiguous=ambiguous,
    )


def check(report: Report, targets: BacktestTargets) -> dict[str, bool | None]:
    """The test of ``report`` against the targets of a calibration file.

    One entry per gate: ``hit_rate`` (``hit_rate_min``), ``false_alarm_ratio``
    (``far_max``), ``lead_time`` (``lead_time_hours_min``, on the mean lead of
    the hits) and ``discrimination`` (``discriminazione_min``). ``None`` when
    the target is not a gate or the measure has no value.
    """
    t = report.test

    def at_least(value: float | None, floor: float | None) -> bool | None:
        return None if value is None or floor is None else value >= floor

    return {
        "hit_rate": at_least(t.hit_rate, targets.hit_rate_min),
        "false_alarm_ratio": None
        if t.false_alarm_ratio is None or targets.far_max is None
        else t.false_alarm_ratio <= targets.far_max,
        "lead_time": at_least(t.mean_lead_hours, targets.lead_time_hours_min),
        "discrimination": at_least(t.discrimination, targets.discriminazione_min),
    }


@dataclass(frozen=True, slots=True)
class Eligibility:
    """Whether a report may support a promotion, check by check.

    Each check is ``True`` (passed), ``False`` (failed) or ``None`` (not
    measurable). ``promotable`` is ``True`` only when every check passed: a
    check with no result is not a pass. ``reasons`` names every check that
    did not pass.
    """

    checks: Mapping[str, bool | None]
    reasons: tuple[str, ...]

    @property
    def promotable(self) -> bool:
        return not self.reasons


def eligibility(
    report: Report,
    targets: BacktestTargets | None = None,
    *,
    max_test_load: float | None = None,
    min_coverage: float | None = None,
) -> Eligibility:
    """The checks a report must pass before its gates can mean anything.

    - ``strict``: built with ``strict=True``;
    - ``independent_cutoff``: the cutoff was chosen on the train;
    - ``test_load``: the test fired at most ``max_test_load`` of its samples
      (the report's ``target_load`` when not given);
    - ``coverage``: the scored samples over the labelled ones, at least
      ``min_coverage`` when given (missingness is the rest);
    - the gates of :func:`check` against ``targets``, when given: a gate
      that is not a target is left out, a gate with no measure is ``None``.
    """
    t = report.test
    ceiling = report.target_load if max_test_load is None else max_test_load
    labelled = t.cases + t.controls + report.train.cases + report.train.controls
    labelled += report.embargoed + report.not_scored
    coverage = (labelled - report.not_scored) / labelled if labelled else None
    checks: dict[str, bool | None] = {
        "strict": report.strict,
        "independent_cutoff": report.cutoff_from == "train",
        "test_load": None if t.load is None else t.load <= ceiling,
    }
    if min_coverage is not None:
        checks["coverage"] = None if coverage is None else coverage >= min_coverage
    if targets is not None:
        gates = {
            "hit_rate": targets.hit_rate_min,
            "false_alarm_ratio": targets.far_max,
            "lead_time": targets.lead_time_hours_min,
            "discrimination": targets.discriminazione_min,
        }
        result = check(report, targets)
        checks.update({k: result[k] for k, target in gates.items() if target is not None})
    reasons = tuple(k for k, v in checks.items() if v is not True)
    return Eligibility(checks, reasons)


# --------------------------------------------------------------------------- strata


class _IffiLike(Protocol):
    @property
    def inventario_scarso(self) -> bool: ...


def iffi_stratum(reliability: _IffiLike | None) -> str:
    """``"thin"`` or ``"surveyed"`` from a ``limen_core.iffi.IffiReliability``; ``"unknown"``."""
    if reliability is None:
        return UNKNOWN
    return "thin" if reliability.inventario_scarso else "surveyed"


def radar_stratum(covered: bool | None) -> str:
    """``"radar"`` when the cell is in the radar's coverage, ``"no radar"`` when not."""
    if covered is None:
        return UNKNOWN
    return "radar" if covered else "no radar"


def basin_stratum(area_km2: float | None, *, edges: Sequence[float] = BASIN_EDGES_KM2) -> str:
    """The band of a basin's area: ``"<10 km2"``, ``"10-100 km2"``, ..., ``">=1000 km2"``."""
    if area_km2 is None or not math.isfinite(area_km2):
        return UNKNOWN
    if list(edges) != sorted(edges) or not edges:
        raise ValueError(f"edges must be increasing and not empty, got {edges}")
    if area_km2 < edges[0]:
        return f"<{edges[0]:g} km2"
    for lo, hi in pairwise(edges):
        if area_km2 < hi:
            return f"{lo:g}-{hi:g} km2"
    return f">={edges[-1]:g} km2"


# --------------------------------------------------------------------------- events


class _DatedLike(Protocol):
    """Shaped like ``ispra_idrogeo.dated.DatedLandslide``."""

    @property
    def source(self) -> str: ...
    @property
    def id(self) -> str: ...
    @property
    def lon(self) -> float | None: ...
    @property
    def lat(self) -> float | None: ...
    @property
    def start(self) -> date: ...
    @property
    def end(self) -> date: ...
    @property
    def time(self) -> str | None: ...
    @property
    def interval_days(self) -> int: ...


class _TriggerLike(Protocol):
    """Shaped like ``ispra_idrogeo.triggers.Trigger``."""

    @property
    def label(self) -> str: ...
    @property
    def rain_only(self) -> bool: ...


_ROME = ZoneInfo("Europe/Rome")


def _idrogeo_earliest(landslide: _DatedLike) -> datetime | None:
    """The start of the first day in Rome, when only the day is known; ``None`` with a time."""
    if landslide.time:
        return None
    day = landslide.start
    return datetime(day.year, day.month, day.day, tzinfo=_ROME).astimezone(UTC)


def _idrogeo_instant(landslide: _DatedLike) -> datetime:
    from ispra_idrogeo.dated import instant_utc

    return instant_utc({"start": landslide.start, "end": landslide.end, "time": landslide.time})


def landslide_events(
    landslides: Iterable[_DatedLike],
    triggers: Mapping[str, _TriggerLike],
    *,
    cell_of: Callable[[float, float], str | None],
    max_interval_days: int = 1,
    rain_only: bool = False,
    keep_unstated: bool = False,
    instant: Callable[[_DatedLike], datetime] | None = None,
) -> list[Event]:
    """The dated landslides that rain set off, as events (``ispra-idrogeo``).

    ``landslides`` are ``DatedLandslide`` records (``dated_landslides``),
    ``triggers`` the ``Trigger`` of each IFFI id (``triggers``). A landslide
    counts when its date is known to ``max_interval_days``, it has a point
    that ``cell_of(lon, lat)`` places in a cell, and its trigger is ``rain``
    (rain alone with ``rain_only``). A landslide with no stated trigger (every
    open-data event, most IFFI records) is left out unless ``keep_unstated``:
    "not said" is not "not rain", and keeping them is a choice to declare.

    The instant is the convention of the family (``instant_utc``: the time in
    Rome, or the end of the day): the latest moment the landslide can have
    happened, so a lead time read from it is an upper bound. Needs the
    ``idrogeo`` extra unless ``instant`` is given. A record with no time also
    carries ``earliest``, midnight in Rome of its first day: the interval
    :func:`label_samples` reads with ``timing="interval"`` (#63). A record
    with a time is exact.
    """
    when = instant or _idrogeo_instant
    out: list[Event] = []
    for ls in landslides:
        if ls.interval_days > max_interval_days or ls.lon is None or ls.lat is None:
            continue
        trigger = triggers.get(ls.id) if ls.source == "iffi" else None
        if trigger is None or trigger.label == "unknown":
            if not keep_unstated:
                continue
        elif trigger.label != "rain" or (rain_only and not trigger.rain_only):
            continue
        cell = cell_of(ls.lon, ls.lat)
        if cell is None:
            continue
        out.append(
            Event(
                f"{ls.source}:{ls.id}",
                "landslide",
                when(ls),
                (cell,),
                ls.source,
                earliest=_idrogeo_earliest(ls),
            )
        )
    return out


class _EmsEventLike(Protocol):
    """Shaped like ``copernicus_ems.truth.ObservedEvent``."""

    @property
    def id(self) -> str: ...
    @property
    def event_time(self) -> datetime: ...
    @property
    def geom(self) -> Any: ...
    @property
    def hazard(self) -> str: ...


class _MaskLike(Protocol):
    """Shaped like ``copernicus_ems.truth.ObservationMask``."""

    @property
    def observed_time(self) -> datetime: ...
    @property
    def geom(self) -> Any: ...


def ems_events(
    observed: Iterable[_EmsEventLike], *, cells_of: Callable[[Any], Iterable[str]]
) -> list[Event]:
    """The polygons of Copernicus EMS observed events, as events in the cells they touch.

    ``cells_of(geom)`` gives the cells a polygon touches (the caller's grid
    and geometry library). The instant is the activation's ``event_time``. A
    polygon that touches no cell is left out.
    """
    out: list[Event] = []
    for e in observed:
        cells = tuple(dict.fromkeys(cells_of(e.geom)))
        if cells:
            out.append(Event(f"ems:{e.id}", e.hazard, e.event_time, cells, "copernicus-ems"))
    return out


def ems_observed(
    masks: Iterable[_MaskLike],
    *,
    cells_of: Callable[[Any], Iterable[str]],
    lookback: timedelta,
) -> list[Observed]:
    """Where the satellite looked: each mask's cells, for events of ``lookback`` before it.

    A mask says "observed, not affected" where no polygon lies; it is given
    only for the products whose observed layer was read. ``lookback`` is how
    long before ``observed_time`` an event would still be seen (water that
    has receded is not): a declared assumption, not a fact of the source.
    """
    if lookback < timedelta(0):
        raise ValueError(f"lookback must be >= 0, got {lookback}")
    return [
        Observed(cell, m.observed_time - lookback, m.observed_time)
        for m in masks
        for cell in dict.fromkeys(cells_of(m.geom))
    ]


def _end_of_day_utc(day: date) -> datetime:
    return datetime.combine(day + timedelta(days=1), time(), tzinfo=UTC)


def perimeter_events(
    perimeters: Iterable[Perimeter],
    *,
    cells_of: Callable[[Mapping[str, Any]], Iterable[str]],
) -> list[Event]:
    """EFFIS burnt perimeters (:func:`limen_core.wildfire.perimeter_of`), as fire events.

    ``cells_of(geometry)`` gives the cells a GeoJSON geometry touches. A
    perimeter with no date is left out. The instant is the end of its day
    (UTC), the latest moment the fire can have started, as for landslides;
    ``earliest`` is the start of that day (UTC), for ``timing="interval"``.
    """
    out: list[Event] = []
    for p in perimeters:
        if p.fire_date is None:
            continue
        cells = tuple(dict.fromkeys(cells_of(p.geometry)))
        if cells:
            out.append(
                Event(
                    f"effis:{p.layer}:{p.id}",
                    "fire",
                    _end_of_day_utc(p.fire_date),
                    cells,
                    "effis",
                    earliest=datetime.combine(p.fire_date, time(), tzinfo=UTC),
                )
            )
    return out


def detection_events(
    detections: Iterable[Detection], *, cell_of: Callable[[float, float], str | None]
) -> list[Event]:
    """FIRMS vegetation-fire detections (:func:`limen_core.wildfire.detection_of`), as events.

    Only type 0 (a vegetation fire) counts. One event per detection, at the
    end of its UTC day (FIRMS gives the day; the hour is not kept here),
    with ``earliest`` the start of that day.
    """
    out: list[Event] = []
    for d in detections:
        if d.detection_type != VEGETATION_FIRE:
            continue
        cell = cell_of(d.lon, d.lat)
        if cell is None:
            continue
        out.append(
            Event(
                f"firms:{d.day.isoformat()}:{d.lon:.5f},{d.lat:.5f}",
                "fire",
                _end_of_day_utc(d.day),
                (cell,),
                "firms",
                earliest=datetime.combine(d.day, time(), tzinfo=UTC),
            )
        )
    return out


__all__ = [
    "BASIN_EDGES_KM2",
    "DEFAULT_LEAD_BANDS",
    "UNKNOWN",
    "Eligibility",
    "Event",
    "Labelled",
    "Observed",
    "Report",
    "Sample",
    "Scorer",
    "Scores",
    "Timing",
    "backtest",
    "basin_stratum",
    "check",
    "detection_events",
    "eligibility",
    "ems_events",
    "ems_observed",
    "engine_scorer",
    "iffi_stratum",
    "label_samples",
    "landslide_events",
    "measure",
    "perimeter_events",
    "radar_stratum",
    "time_split",
]

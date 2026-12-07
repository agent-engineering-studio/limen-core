"""How good a warning was: separation, contingency, calibration, lead time.

Limen measures itself in many places: a backtest per hazard, the measures of
the radar and of the triggers, the training of the landslide model, the daily
check of the events of the news. Each had its own copy of the same few
numbers. They live here once, in plain Python (no numpy, no scikit-learn), so
that a measure in Limen, in a notebook or in a library gives the same answer.

- **Separation:** :func:`auc` (Mann-Whitney, ties count half), with the
  variants :func:`auc_of` (scores and labels), :func:`paired_auc` (each case
  against its own controls) and :func:`stratified_auc` (within strata,
  weighted by the pairs each holds).
- **Contingency at a threshold:** :class:`Contingency`, with hit rate, false
  alarm ratio, specificity, TSS and CSI; :func:`threshold_for_recall` for the
  operating point that catches a given share of the events.
- **Cutoff at an alert budget:** :func:`cutoff_for_share` (the cutoff that
  fires a share of the values, and the share it really fires) and
  :func:`cutoff_at_most` (the cutoff that fires *at most* a share of many
  rows of values), both kept for parity with the measures already
  published; :func:`strict_cutoff`, the budget that never exceeds
  ``floor(share * n)`` and says its denominator; :func:`recall_cutoff`, the
  exact operating point for a recall.
- **Calibration:** :func:`brier` and :func:`reliability_bins`.
- **Lead time:** :func:`mean_lead_hours`, and :func:`event_outcome`, the rules
  that call a warned event *ahead*, *at the same time*, *missed* or *not
  verifiable*, judging the forecast against the background of the place.

Not measured is not zero: a rate with an empty denominator is ``None``, and a
``None`` or NaN score is left out. These are measures, not alerts: the
official warning is the criticality bulletin of the Civil Protection
Department.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from typing import Final, Literal

from limen_common.stats import quantile as _common_quantile
from rainfall_thresholds import auc as _auc


def _finite(values: Iterable[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(v)]


def _share(value: float, what: str) -> Fraction:
    """``value`` in ``[0, 1]``, as the ratio it was meant to be.

    ``0.29 * 100`` is ``28.999999999999996`` in binary floating point, and
    ``2 / 6 * 6`` is ``1.9999999999999998``: a floor of either would cost one
    alert the budget allows. The share is read as the nearest fraction with a
    denominator up to a million (``29/100``, ``1/3``), an error below 1e-12.
    """
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"{what} must be in [0, 1], got {value}")
    return Fraction(value).limit_denominator(1_000_000)


# --------------------------------------------------------------------------- separation


def auc(cases: Iterable[float | None], controls: Iterable[float | None]) -> float | None:
    """The chance that a case scores higher than a control; ties count half.

    ``None``, NaN and infinite scores are left out; ``None`` without a case or
    without a control. With many tied scores (zeros, say) it measures the
    order of the few that are not tied, and says nothing about the level.
    """
    return _auc(_finite(cases), _finite(controls))


def auc_of(scores: Sequence[float | None], labels: Sequence[bool]) -> float | None:
    """:func:`auc` from one list of scores and one of labels (``True`` is a case)."""
    if len(scores) != len(labels):
        raise ValueError(f"{len(scores)} scores and {len(labels)} labels")
    return auc(
        (s for s, y in zip(scores, labels, strict=True) if y),
        (s for s, y in zip(scores, labels, strict=True) if not y),
    )


def paired_auc(
    groups: Iterable[tuple[Sequence[float | None], Sequence[float | None]]],
) -> tuple[float | None, int]:
    """Each case against the controls of its own group only, and how many pairs.

    A group is ``(cases, controls)``: a landslide and the places chosen for it
    on the same day, say. A case above its control scores 1, a tie 0.5. The
    answer is the share over every pair, ``None`` with no pair. A ``None``,
    NaN or infinite score makes no pair: not measured is not a loss.
    """
    points = 0.0
    pairs = 0
    for cases, controls in groups:
        known = _finite(controls)
        for c in _finite(cases):
            for k in known:
                points += 1.0 if c > k else 0.5 if c == k else 0.0
                pairs += 1
    return (points / pairs if pairs else None), pairs


def stratified_auc(
    scores: Sequence[float | None],
    labels: Sequence[bool],
    strata: Sequence[str],
) -> tuple[float | None, int]:
    """The AUC within each stratum, averaged with the weight of its pairs.

    A stratum (a node of a grid and a band of height, say) compares a case
    only with controls like it; one with no case or no control does not
    count. Returns the average, ``None`` when no stratum counts, and how many
    strata did. A ``None``, NaN or infinite score is left out, and the weight
    of a stratum is the pairs it really holds.
    """
    if not len(scores) == len(labels) == len(strata):
        raise ValueError("scores, labels and strata must have the same length")
    by_stratum: dict[str, tuple[list[float], list[float]]] = {}
    for s, y, k in zip(scores, labels, strata, strict=True):
        if s is not None and math.isfinite(s):
            by_stratum.setdefault(k, ([], []))[0 if y else 1].append(float(s))
    total = 0.0
    weights = 0.0
    used = 0
    for key in sorted(by_stratum):
        pos, neg = by_stratum[key]
        a = _auc(pos, neg)
        if a is None:
            continue
        weight = float(len(pos) * len(neg))
        total += a * weight
        weights += weight
        used += 1
    return (total / weights if weights else None), used


# --------------------------------------------------------------------------- contingency


@dataclass(frozen=True, slots=True)
class Contingency:
    """The four counts of a yes/no warning against what happened.

    ``excluded`` counts the cases with no score (``None``, NaN, infinite):
    they are in none of the four, since an unmeasured case was neither warned
    nor left quiet.
    """

    hits: int
    false_alarms: int
    misses: int
    correct_negatives: int
    excluded: int = 0

    @classmethod
    def at(
        cls, labels: Sequence[bool], scores: Sequence[float | None], *, threshold: float
    ) -> Contingency:
        """The counts with a warning wherever ``score >= threshold``."""
        if len(labels) != len(scores):
            raise ValueError(f"{len(labels)} labels and {len(scores)} scores")
        tp = fp = fn = tn = out = 0
        for y, s in zip(labels, scores, strict=True):
            if s is None or not math.isfinite(s):
                out += 1
                continue
            warned = s >= threshold
            if warned and y:
                tp += 1
            elif warned:
                fp += 1
            elif y:
                fn += 1
            else:
                tn += 1
        return cls(tp, fp, fn, tn, out)

    @property
    def hit_rate(self) -> float | None:
        """Of the events, the share warned (probability of detection, sensitivity)."""
        n = self.hits + self.misses
        return self.hits / n if n else None

    @property
    def false_alarm_ratio(self) -> float | None:
        """Of the warnings, the share with no event."""
        n = self.hits + self.false_alarms
        return self.false_alarms / n if n else None

    @property
    def specificity(self) -> float | None:
        """Of the quiet cases, the share left quiet."""
        n = self.correct_negatives + self.false_alarms
        return self.correct_negatives / n if n else None

    @property
    def tss(self) -> float | None:
        """True skill statistic: hit rate + specificity - 1, blind to how rare the events are."""
        h, s = self.hit_rate, self.specificity
        return None if h is None or s is None else h + s - 1.0

    @property
    def csi(self) -> float | None:
        """Critical success index: hits over hits, misses and false alarms."""
        n = self.hits + self.misses + self.false_alarms
        return self.hits / n if n else None


def quantile(values: Sequence[float], q: float) -> float:
    """The ``q`` quantile with linear interpolation (numpy's default).

    A thin alias of :func:`limen_common.stats.quantile` (method ``"linear"``)
    that keeps this module's contract: ``NaN`` is left out, as there, but with
    no value left the answer is a ``ValueError``, not ``None``. An infinite
    value is a ``ValueError`` too.
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    result = _common_quantile(values, q)
    if result is None:
        raise ValueError("no values")
    return result


def threshold_for_recall(
    labels: Sequence[bool], scores: Sequence[float], recall: float
) -> float | None:
    """The ``1 - recall`` quantile of the scores of the events, interpolated.

    "What does it cost to catch 70 % of them?", kept for parity with the
    measures already published. Interpolation does **not** guarantee the
    recall: with the events at ``[0.2, 0.8]`` and ``recall=0.9`` the answer is
    ``0.26`` and catches one of two. For the highest threshold that catches at
    least ``recall`` of the events, see :func:`recall_cutoff`. ``None`` with
    no event.
    """
    positives = [s for s, y in zip(scores, labels, strict=True) if y]
    return quantile(positives, 1.0 - recall) if positives else None


# --------------------------------------------------------------------------- alert budget


def cutoff_for_share(values: Iterable[float], share: float) -> tuple[float, float]:
    """The cutoff that fires the share ``share`` of ``values``, and the share it really fires.

    The cutoff is the k-th highest value, ``k = max(1, round(share * n))``; a
    value fires when it is ``>=`` the cutoff. On a tie at the k-th value the
    share that really fires can exceed ``share``. Zero never fires: a cutoff
    of zero or below rises to the lowest positive value, ``inf`` when there is
    none. Without values the answer is ``(inf, 0.0)``.

    Limen's gate at equal load (#243, #352): two variants compared on the
    events they catch when they fire the same share of cells. It is the
    cutoff of ``rainfall_thresholds.measure.cutoff_at_budget(values, share,
    floor=0)``, but it also returns the share that really fires, does not
    drop ``None`` or NaN and does not check ``share``. For a cutoff that
    never fires more than the share, see :func:`cutoff_at_most`.
    """
    ordered = sorted(values, reverse=True)
    k = max(1, round(share * len(ordered)))
    cutoff = ordered[k - 1] if ordered else 0.0
    if cutoff <= 0.0:
        cutoff = min((x for x in ordered if x > 0.0), default=math.inf)
    fired = sum(x >= cutoff for x in ordered) / len(ordered) if ordered else 0.0
    return cutoff, fired


def cutoff_at_most(rows: Iterable[Collection[float]], share: float) -> float:
    """The cutoff that fires **at most** the share ``share`` of all the values of ``rows``.

    ``rows`` are the values in pieces (one per hour, say, each a list or an
    ``array``): they are read as one, with no copy, keeping only the
    ``k + 1`` highest (``k = round(share * n)``). A value fires when it is
    ``>=`` the cutoff. When the values tied at the k-th would fire more than
    ``k``, the cutoff rises to the next higher distinct value (``inf`` when
    there is none), so a calibrated score with many equal steps cannot win
    by firing more (Limen #483). A share that rounds to no value, and a
    cutoff of zero or below, give ``inf``: zero never fires.

    Unlike :func:`cutoff_for_share` and
    ``rainfall_thresholds.measure.cutoff_at_budget``, which keep the k-th
    value and let a tie exceed the share, this one never exceeds it.
    """
    pieces = list(rows)
    n = sum(len(r) for r in pieces)
    k = round(share * n)
    if k == 0:
        return math.inf
    top = heapq.nlargest(k + 1, (v for r in pieces for v in r))
    cutoff = top[k - 1]
    if len(top) > k and top[k] == cutoff:
        cutoff = min((v for v in top[:k] if v > cutoff), default=math.inf)
    return cutoff if cutoff > 0.0 else math.inf


@dataclass(frozen=True, slots=True)
class BudgetCutoff:
    """A cutoff at a strict alert budget, with its denominator.

    ``n`` are the values that could fire (finite), in the unit of the rows:
    cell-hours, samples or municipality-days are three different budgets, and
    ``unit`` says which one this is. ``budget`` is ``floor(share * n)``,
    ``fired`` how many values are ``>= cutoff``: never more than ``budget``.
    ``excluded`` are the values with no measure (``None``, NaN, infinite).
    """

    cutoff: float
    share: float
    n: int
    budget: int
    fired: int
    excluded: int
    unit: str = "value"

    @property
    def fired_share(self) -> float | None:
        """The share that really fires; ``None`` with no value."""
        return self.fired / self.n if self.n else None


def strict_cutoff(
    rows: Iterable[Collection[float | None]], share: float, *, unit: str = "value"
) -> BudgetCutoff:
    """The cutoff that fires **at most** ``floor(share * n)`` of the values of ``rows``.

    ``share`` must be in ``[0, 1]`` and is read as the ratio it was meant to
    be (:func:`_share`). Values with no measure are left out of ``n`` and
    counted in ``excluded``. When the values tied at the budget would fire
    more than it, the cutoff rises to the next higher distinct value; zero
    and below never fire; ``inf`` fires nothing.

    It differs from :func:`cutoff_at_most` (``round``) only where
    ``share * n`` has a fractional part of one half or more: there the old
    budget is one value larger. The old one stays for the results already
    published (Limen #826).
    """
    exact = _share(share, "share")
    values: list[float] = []
    excluded = 0
    for row in rows:
        for v in row:
            if v is not None and math.isfinite(v):
                values.append(float(v))
            else:
                excluded += 1
    n = len(values)
    budget = math.floor(exact * n)
    cutoff = math.inf
    if budget:
        top = heapq.nlargest(budget + 1, values)
        cutoff = top[budget - 1]
        if len(top) > budget and top[budget] == cutoff:
            cutoff = min((v for v in top[:budget] if v > cutoff), default=math.inf)
        if cutoff <= 0.0:
            cutoff = math.inf
    fired = sum(v >= cutoff for v in values) if cutoff != math.inf else 0
    return BudgetCutoff(cutoff, share, n, budget, fired, excluded, unit)


@dataclass(frozen=True, slots=True)
class RecallCutoff:
    """The highest threshold that catches at least ``target`` of the events.

    ``positives`` are the events with a measured score, the denominator;
    ``excluded`` the events without one, which no threshold can catch and
    which are reported, not hidden. ``threshold`` is ``inf`` for a target of
    zero: nothing needs warning.
    """

    threshold: float
    target: float
    positives: int
    caught: int
    excluded: int

    @property
    def recall(self) -> float:
        return self.caught / self.positives


def recall_cutoff(
    labels: Sequence[bool], scores: Sequence[float | None], recall: float
) -> RecallCutoff | None:
    """The exact empirical operating point for ``recall``, from the order statistics.

    With the events' measured scores sorted from the highest, the threshold
    is the ``m``-th, ``m = ceil(recall * P)``: every event tied with it is
    caught too, so the recall reached is at least ``recall``, and no higher
    threshold reaches it. ``None`` when no event has a measured score.
    """
    if len(labels) != len(scores):
        raise ValueError(f"{len(labels)} labels and {len(scores)} scores")
    exact = _share(recall, "recall")
    positives: list[float] = []
    excluded = 0
    for y, s in zip(labels, scores, strict=True):
        if not y:
            continue
        if s is not None and math.isfinite(s):
            positives.append(float(s))
        else:
            excluded += 1
    if not positives:
        return None
    needed = math.ceil(exact * len(positives))
    if needed == 0:
        return RecallCutoff(math.inf, recall, len(positives), 0, excluded)
    threshold = sorted(positives, reverse=True)[needed - 1]
    caught = sum(s >= threshold for s in positives)
    return RecallCutoff(threshold, recall, len(positives), caught, excluded)


# --------------------------------------------------------------------------- calibration


def _probabilities(probabilities: Iterable[float]) -> None:
    for p in probabilities:
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"a probability must be in [0, 1], got {p}")


def brier(labels: Sequence[bool], probabilities: Sequence[float]) -> float | None:
    """The mean squared difference between probability and outcome; ``None`` when empty.

    A value outside ``[0, 1]``, or not finite, is not a probability: ``ValueError``.
    """
    if len(labels) != len(probabilities):
        raise ValueError(f"{len(labels)} labels and {len(probabilities)} probabilities")
    _probabilities(probabilities)
    if not labels:
        return None
    return sum((p - float(y)) ** 2 for y, p in zip(labels, probabilities, strict=True)) / len(
        labels
    )


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One band of forecast probability: what was said and how often it happened."""

    lo: float
    hi: float
    predicted_mean: float
    observed_freq: float
    count: int


def reliability_bins(
    pairs: Iterable[tuple[float, bool]], *, n_bins: int = 10
) -> list[ReliabilityBin]:
    """The pairs (probability, outcome) in ``n_bins`` equal bands; empty bands left out.

    A band whose ``predicted_mean`` is close to its ``observed_freq`` is well
    calibrated. A value outside ``[0, 1]``, or not finite, is ``ValueError``.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for p, observed in pairs:
        _probabilities((p,))
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        buckets.setdefault(idx, []).append((p, observed))
    out: list[ReliabilityBin] = []
    for i in range(n_bins):
        b = buckets.get(i)
        if not b:
            continue
        predicted = [p for p, _ in b]
        out.append(
            ReliabilityBin(
                lo=i / n_bins,
                hi=(i + 1) / n_bins,
                predicted_mean=sum(predicted) / len(predicted),
                observed_freq=sum(1 for _, o in b if o) / len(b),
                count=len(b),
            )
        )
    return out


# --------------------------------------------------------------------------- lead time


def mean_lead_hours(
    issued: Sequence[datetime], events: Sequence[datetime], *, hits: Sequence[bool]
) -> float | None:
    """The mean hours from warning to event over the hits that came before it; ``None`` if none."""
    deltas = [
        (e - i).total_seconds() / 3600.0
        for i, e, hit in zip(issued, events, hits, strict=True)
        if hit and e > i
    ]
    return sum(deltas) / len(deltas) if deltas else None


#: The rank of a risk class: the order in which they warn.
LEVEL_RANK: Final[Mapping[str | None, int]] = {
    None: 0,
    "None": 0,
    "Low": 1,
    "Moderate": 2,
    "High": 3,
    "VeryHigh": 4,
}
#: Under this many hours a warning leaves no time to act.
MIN_LEAD_HOURS: Final = 6
#: The background starts this long before the event.
BACKGROUND_SPAN: Final = timedelta(days=10)

Verdict = Literal["not_verifiable", "ahead", "same_time", "missed"]
Reason = Literal[
    "before_history",
    "background_gone",
    "no_cells",
    "hazard_not_assessed",
    "background_not_assessed",
    "weather_missing",
    "ahead_of_background",
    "sweep_rose",
    "no_forecast_run",
    "below_background",
]


@dataclass(frozen=True, slots=True)
class Run:
    """One forecast run that aimed at the event, with the class it gave."""

    issued: datetime
    level: str


@dataclass(frozen=True, slots=True)
class EventRecord:
    """What the forecasts said about one event's place in the days before it.

    ``None`` on a flag means *not recorded* (an older record), which never
    downgrades the verdict; ``False`` means *recorded as not done*.
    """

    event: datetime
    #: The first forecast kept; ``None`` when there is none.
    history_from: datetime | None
    #: The highest class of the place in the days before, when nothing happened.
    background: str | None
    #: The highest class any forecast gave.
    forecast_max: str | None
    #: Forecast runs that aimed at the event with a class above nothing.
    runs: Sequence[Run] = ()
    #: How many cells of the place were assessed.
    cells: int = 0
    #: The first stored day of the partitioned history, if it is partitioned.
    partitions_from: datetime | None = None
    hazard_assessed: bool | None = None
    background_assessed: bool | None = None
    forecast_assessed: bool | None = None
    #: The hourly sweep: its highest class and when it first reached Moderate.
    now_max: str | None = None
    now_first_moderate: datetime | None = None
    now_measured: bool = False
    now_unmeasured: bool = False


@dataclass(frozen=True, slots=True)
class Outcome:
    verdict: Verdict
    reason: Reason
    #: Hours from the first run above the background to the event.
    lead_hours: float | None = None
    #: The highest class among those runs.
    level: str | None = None


def lead_above_background(record: EventRecord) -> tuple[float, str] | None:
    """Hours from the first run with a class **above** the background to the event.

    With the highest class among those runs; ``None`` when none is above.
    Unrounded. This is the lead that counts: with a High background, a High
    forecast 72 hours ahead and a VeryHigh 20 hours ahead are 20 hours of
    lead, not 72.
    """
    floor = LEVEL_RANK[record.background]
    above = [r for r in record.runs if LEVEL_RANK.get(r.level, 0) > floor]
    if not above:
        return None
    first = min(r.issued for r in above)
    level = max((r.level for r in above), key=lambda k: LEVEL_RANK[k])
    return (record.event - first).total_seconds() / 3600, level


def event_outcome(
    record: EventRecord,
    *,
    min_lead_hours: float = MIN_LEAD_HOURS,
    background_span: timedelta = BACKGROUND_SPAN,
) -> Outcome:
    """Was the event warned ahead, at the same time, missed, or can it not be told?

    In order: an event before the forecast history, a background no longer
    stored, a place with no cell, a hazard or a background not assessed, or
    missing weather with nothing else to go on, are not verifiable. A run
    above the background at least ``min_lead_hours`` ahead is *ahead*. The
    hourly sweep above the background before the event is *same time*. With
    no run that aimed at the event the silence is not calm: not verifiable.
    Otherwise *missed*.

    A forecast at the background class is not a signal: where a place sits at
    Moderate every day, a Moderate forecast is the ground, not a warning.
    """
    e = record.event
    if record.history_from is None or record.history_from > e:
        return Outcome("not_verifiable", "before_history")
    if (
        record.partitions_from is not None
        and record.partitions_from.replace(tzinfo=e.tzinfo) > e - background_span
    ):
        return Outcome("not_verifiable", "background_gone")
    if not record.cells:
        return Outcome("not_verifiable", "no_cells")
    if record.hazard_assessed is False:
        return Outcome("not_verifiable", "hazard_not_assessed")
    if record.background_assessed is False:
        return Outcome("not_verifiable", "background_not_assessed")
    if record.now_unmeasured and not record.now_measured and not record.runs:
        return Outcome("not_verifiable", "weather_missing")

    above = lead_above_background(record)
    if above is not None and above[0] >= min_lead_hours:
        return Outcome("ahead", "ahead_of_background", lead_hours=above[0], level=above[1])
    if (
        LEVEL_RANK[record.now_max] > LEVEL_RANK[record.background]
        and record.now_first_moderate is not None
        and record.now_first_moderate < e
    ):
        return Outcome("same_time", "sweep_rose", level=record.now_max)
    if record.forecast_assessed is False and not record.runs:
        return Outcome("not_verifiable", "no_forecast_run")
    return Outcome("missed", "below_background", level=record.forecast_max)


__all__ = [
    "BACKGROUND_SPAN",
    "LEVEL_RANK",
    "MIN_LEAD_HOURS",
    "BudgetCutoff",
    "Contingency",
    "EventRecord",
    "Outcome",
    "Reason",
    "RecallCutoff",
    "ReliabilityBin",
    "Run",
    "Verdict",
    "auc",
    "auc_of",
    "brier",
    "cutoff_at_most",
    "cutoff_for_share",
    "event_outcome",
    "lead_above_background",
    "mean_lead_hours",
    "paired_auc",
    "quantile",
    "recall_cutoff",
    "reliability_bins",
    "stratified_auc",
    "strict_cutoff",
    "threshold_for_recall",
]

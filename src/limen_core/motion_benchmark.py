"""Do the as-of motion features of EGMS tell landslide cells apart? The benchmark (#42).

``egms_client.asof.motion_before`` and ``egms_client.analysis.trend_change``
read a cell's ground motion *before* a day, without leaking what came after.
Before Limen reads them (the ``insar_*`` fields of ``StaticFactors``), they
have to separate the cells of slow landslides from cells without one better
than a coin: the release-wide features of EGMS read an AUC of 0.48 to 0.54
(:mod:`limen_core.cases`).

The cases are of two kinds:

* cells inside an IFFI polygon of a slow movement (:data:`SLOW_MOVEMENTS`,
  or a velocity class InSAR can follow, :data:`SLOW_VELOCITIES`), read as of
  one day the caller chooses (they have no date of their own);
* cells around a dated slow landslide (``ispra_idrogeo.dated``), read as of
  its day.

The controls are cells with points of the same tile and no landslide within
a ring of cells, each given the day of a case (:func:`limen_core.cases.matched_controls`).
:func:`benchmark` gives, for each feature, the AUC with a bootstrap interval
(:func:`bootstrap_auc`), over all the rows and within each stratum: region,
EGMS reliability (:func:`reliability_stratum`), kind of case.

Pure functions, no I/O: reading EGMS and IdroGEO is the script's
(``benchmarks/egms_motion.py``). What this prints is a measure, not a
verdict, and no number of it enters the engine. Only an interval wholly above
0.5 says a feature beats chance *in that sample*.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Final, Literal

from limen_core.cases import CellBox, cell_at
from limen_core.verification import auc

#: IFFI ``tipo_movimento`` codes of the movements that are slow as a rule:
#: the IdroGEO dictionary ``tipo_movimento``, read on 2026-12-03. Falls,
#: rapid flows and sinkholes (1, 5, 6, and the areas 9, 10, 11) move faster
#: than InSAR follows or not at all between two passes; complex movements
#: (7) mix both and are left out. A choice, not a measure.
SLOW_MOVEMENTS: Final[Mapping[int, str]] = {
    2: "Scivolamento rotazionale/traslativo",
    3: "Espansione",
    4: "Colamento lento",
    8: "DGPV",
}

#: IFFI ``velocita`` classes InSAR can follow (Cruden and Varnes, 1996):
#: 1 "estremamente lento (< 16 mm/anno)", 2 "molto lento (< 1,6 m/anno)".
#: From class 3 (< 13 m/month) a C-band pass every six days loses the phase.
SLOW_VELOCITIES: Final = frozenset({1, 2})

Kind = Literal["case", "control"]


def is_slow(movement: int | None, velocity: int | None = None) -> bool | None:
    """Whether a landslide is slow enough for InSAR; ``None`` when nothing says.

    The velocity class, when given (not 0, "n.d."), decides; else the type of
    movement. Unknown on both is ``None``, not "fast".
    """
    if velocity is not None and velocity != 0:
        return velocity in SLOW_VELOCITIES
    if movement is None or movement == 0:
        return None
    return movement in SLOW_MOVEMENTS


def reliability_stratum(score: float | None, *, reliable_from: float = 0.5) -> str:
    """The EGMS reliability of a cell as a stratum: reliable, unreliable or not measured.

    ``score`` is ``egms_client.reliability.trust(...).score`` at the cell
    (``None`` where no point is); ``reliable_from`` is that library's
    ``RELIABLE_FROM``.
    """
    if score is None or not math.isfinite(score):
        return "not_measured"
    return "reliable" if score >= reliable_from else "unreliable"


# --------------------------------------------------------------------------- cells


def _inside(x: float, y: float, ring: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(ring)
    for i in range(n):
        (ax, ay), (bx, by) = ring[i], ring[(i + 1) % n]
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def cells_in_polygon(
    rings: Sequence[Sequence[tuple[float, float]]], *, size_m: float = 1_000.0
) -> set[str]:
    """The ids of the cells whose centre falls inside a polygon (EPSG:3035 metres).

    ``rings`` is the outer ring then its holes. A polygon smaller than a cell
    that holds no centre still gives the cell of its first vertex: a slow
    landslide of 300 m is in some cell.
    """
    if not rings or not rings[0]:
        return set()
    outer = rings[0]
    xs = [p[0] for p in outer]
    ys = [p[1] for p in outer]
    first = cell_at(min(xs), min(ys), size_m=size_m)
    last = cell_at(max(xs), max(ys), size_m=size_m)
    out: set[str] = set()
    x = first.minx + size_m / 2
    while x < last.maxx:
        y = first.miny + size_m / 2
        while y < last.maxy:
            if _inside(x, y, outer) and not any(_inside(x, y, h) for h in rings[1:]):
                out.add(cell_at(x, y, size_m=size_m).id)
            y += size_m
        x += size_m
    if not out:
        out.add(cell_at(*outer[0], size_m=size_m).id)
    return out


# --------------------------------------------------------------------------- features


@dataclass(frozen=True, slots=True)
class PointTrend:
    """One point's best two-slope fit, as ``egms_client.analysis.trend_change`` gives it."""

    breakpoint: date | None
    change: float | None
    delta_bic: float | None


def trend_features(
    points: Iterable[PointTrend], *, as_of: date, min_delta_bic: float = 10.0
) -> dict[str, float | None]:
    """The cell's ``trend_change`` features as of a day.

    The fits must have been made on the series before ``as_of`` only
    (``trend_change(frame, end=as_of - 1 day)``); a breakpoint on or after
    ``as_of`` is then impossible, and is refused here too. ``min_delta_bic``
    10 is "strong evidence" for two slopes, as the library says.

    * ``share_broken``: the share of points with a change of slope;
    * ``abs_change_broken``: the median ``|change|`` (mm/year) of those;
    * ``max_delta_bic``: the strongest evidence of a change in the cell.

    ``None`` without a point that has a fit; ``abs_change_broken`` ``None``
    when no point broke.
    """
    fitted = [p for p in points if p.delta_bic is not None and math.isfinite(p.delta_bic)]
    for p in fitted:
        if p.breakpoint is not None and p.breakpoint >= as_of:
            raise ValueError(f"a breakpoint on {p.breakpoint} is not before {as_of}: a leak")
    if not fitted:
        return {"share_broken": None, "abs_change_broken": None, "max_delta_bic": None}
    broken = [
        abs(p.change)
        for p in fitted
        if p.delta_bic is not None
        and p.delta_bic >= min_delta_bic
        and p.change is not None
        and math.isfinite(p.change)
    ]
    return {
        "share_broken": len(broken) / len(fitted),
        "abs_change_broken": _median(broken),
        "max_delta_bic": max(p.delta_bic for p in fitted if p.delta_bic is not None),
    }


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


# --------------------------------------------------------------------------- the measure


@dataclass(frozen=True, slots=True)
class Interval:
    """An AUC and its bootstrap interval; ``None`` without a case or a control."""

    auc: float | None
    low: float | None
    high: float | None
    cases: int
    controls: int
    resamples: int
    level: float

    @property
    def beats_chance(self) -> bool | None:
        """``True`` when the whole interval is above 0.5; ``None`` without an interval."""
        return None if self.low is None else self.low > 0.5


def bootstrap_auc(
    cases: Sequence[float | None],
    controls: Sequence[float | None],
    *,
    resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """The AUC of cases against controls, with a percentile bootstrap interval.

    Cases and controls are resampled apart, with replacement, so each
    resample keeps their numbers. ``None`` and NaN scores are left out
    first. The draw depends only on ``seed``.
    """
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    pos = [float(v) for v in cases if v is not None and math.isfinite(v)]
    neg = [float(v) for v in controls if v is not None and math.isfinite(v)]
    point = auc(pos, neg)
    if point is None:
        return Interval(None, None, None, len(pos), len(neg), resamples, level)
    rng = random.Random(seed)
    draws = sorted(
        a
        for _ in range(resamples)
        if (a := auc(rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg)))) is not None
    )
    tail = (1 - level) / 2
    low = draws[max(0, math.floor(tail * len(draws)))]
    high = draws[min(len(draws) - 1, math.ceil((1 - tail) * len(draws)) - 1)]
    return Interval(point, low, high, len(pos), len(neg), resamples, level)


@dataclass(frozen=True, slots=True)
class Row:
    """One cell read as of one day: a case or a control, its strata and its features."""

    cell: CellBox
    as_of: date
    kind: Kind
    #: ``{"region": "Toscana", "reliability": "reliable", "source": "iffi_polygon"}``.
    strata: Mapping[str, str] = field(default_factory=dict)
    #: ``None``: not measured (no point, too few acquisitions...).
    features: Mapping[str, float | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Result:
    """The AUC of one feature in one stratum (``("all", "all")`` for every row)."""

    feature: str
    stratum: str
    value: str
    interval: Interval
    #: Rows of the stratum the feature had no value for (cases, controls).
    unmeasured: tuple[int, int]


def benchmark(
    rows: Sequence[Row],
    scores: Mapping[str, Callable[[Row], float | None]],
    *,
    strata: Sequence[str] = ("region", "reliability", "source"),
    resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    min_rows: int = 1,
) -> list[Result]:
    """For each score: the AUC over all the rows, then within each value of each stratum.

    A score turns a row into a number, higher meaning "more like a
    landslide" (``abs`` of a velocity, say); ``None`` leaves the row out and
    counts it in ``unmeasured``. A stratum value with fewer than ``min_rows``
    cases or controls is left out. A control takes the strata of its own
    cell: the reliability of a control is its own, not its case's.
    """
    groups: list[tuple[str, str, list[Row]]] = [("all", "all", list(rows))]
    for name in strata:
        values = sorted({r.strata[name] for r in rows if name in r.strata})
        groups += [(name, v, [r for r in rows if r.strata.get(name) == v]) for v in values]
    out: list[Result] = []
    for feature, of in scores.items():
        for name, value, members in groups:
            pos = [of(r) for r in members if r.kind == "case"]
            neg = [of(r) for r in members if r.kind == "control"]
            if min(len(pos), len(neg)) < min_rows:
                continue
            interval = bootstrap_auc(pos, neg, resamples=resamples, level=level, seed=seed)
            missing = (pos.count(None), neg.count(None))
            out.append(Result(feature, name, value, interval, missing))
    return out


def feature(
    name: str, transform: Callable[[float], float] = float
) -> Callable[[Row], float | None]:
    """A score reading ``row.features[name]`` through ``transform`` (``abs``, a sign)."""

    def of(row: Row) -> float | None:
        v = row.features.get(name)
        return None if v is None or not math.isfinite(v) else transform(v)

    return of


__all__ = [
    "SLOW_MOVEMENTS",
    "SLOW_VELOCITIES",
    "Interval",
    "Kind",
    "PointTrend",
    "Result",
    "Row",
    "benchmark",
    "bootstrap_auc",
    "cells_in_polygon",
    "feature",
    "is_slow",
    "reliability_stratum",
    "trend_features",
]

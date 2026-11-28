"""Cells with a landslide against cells without one: the rows of a measure.

To know whether a feature of the ground tells the cells where a landslide
happened from the others, the feature is read in both, *as of* the same kind
of day. This module builds those rows from plain values; reading the feature
and the landslides is the caller's (``tools/measure_motion_asof.py``).

* :func:`cell_at`: the square of the grid a point falls in, on the EEA grid
  (EPSG:3035 metres, squares aligned on multiples of their side). The id is
  the one ``egms-client`` gives its cells: ``"1000m_E4400000_N2000000"``.
* :func:`matched_controls`: cells with no landslide near them, each given the
  date of a case. Matching the dates keeps the season and the year out of
  the comparison: a control read in August is compared with a landslide of
  August.
* :func:`compare_scores`: for each score, how often a case scores higher
  than a control (the AUC), with how many of each it rests on.

An AUC of 0.5 is a coin; the release-wide features of EGMS read 0.48 to 0.54
for Limen's landslide cells. Pure functions, no I/O.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Final

from rainfall_thresholds import auc

#: The side of a cell, in metres: the grid Limen scores on.
CELL_SIZE_M: Final = 1_000.0


@dataclass(frozen=True, slots=True)
class CellBox:
    """A square of the grid in EPSG:3035 metres, with the id egms-client gives it."""

    id: str
    minx: float
    miny: float
    maxx: float
    maxy: float


def cell_at(x: float, y: float, *, size_m: float = CELL_SIZE_M) -> CellBox:
    """The square of side ``size_m`` that holds the point ``(x, y)`` (EPSG:3035 metres)."""
    if size_m <= 0:
        raise ValueError(f"size_m must be > 0, got {size_m}")
    minx = math.floor(x / size_m) * size_m
    miny = math.floor(y / size_m) * size_m
    return CellBox(f"{size_m:g}m_E{minx:.0f}_N{miny:.0f}", minx, miny, minx + size_m, miny + size_m)


def around(cell: CellBox, *, rings: int = 1) -> set[str]:
    """The ids of ``cell`` and of the ``rings`` rings of cells around it."""
    size = cell.maxx - cell.minx
    cx, cy = cell.minx + size / 2, cell.miny + size / 2
    return {
        cell_at(cx + i * size, cy + j * size, size_m=size).id
        for i in range(-rings, rings + 1)
        for j in range(-rings, rings + 1)
    }


def matched_controls(
    cases: Sequence[tuple[CellBox, date]],
    candidates: Iterable[CellBox],
    *,
    excluded: Iterable[str],
    per_case: int,
    seed: int,
) -> list[tuple[CellBox, date]]:
    """``per_case`` controls for each case: a candidate cell not ``excluded``, with the case's date.

    A control cell is used at most once per date. When there are too few
    candidates, a case gets fewer controls: never the same pair twice. The
    draw depends only on ``seed`` and on the order of the inputs.
    """
    if per_case < 1:
        raise ValueError(f"per_case must be at least 1, got {per_case}")
    banned = set(excluded)
    pool = [c for c in candidates if c.id not in banned]
    rng = random.Random(seed)
    used: set[tuple[str, date]] = set()
    out: list[tuple[CellBox, date]] = []
    for _case, when in cases:
        order = rng.sample(pool, len(pool))
        taken = 0
        for cell in order:
            if taken == per_case:
                break
            if (cell.id, when) in used:
                continue
            used.add((cell.id, when))
            out.append((cell, when))
            taken += 1
    return out


@dataclass(frozen=True, slots=True)
class Separation:
    """How one score tells cases from controls."""

    score: str
    #: The chance that a case scores higher than a control; ``None`` without both.
    auc: float | None
    #: The cases and the controls that had a value (not measured is left out).
    cases: int
    controls: int


def compare_scores[R](
    cases: Sequence[R],
    controls: Sequence[R],
    scores: Mapping[str, Callable[[R], float | None]],
) -> list[Separation]:
    """The AUC of each score, in the order of ``scores``; a ``None`` score leaves the row out."""
    out: list[Separation] = []
    for name, of in scores.items():
        pos = [v for r in cases if (v := of(r)) is not None]
        neg = [v for r in controls if (v := of(r)) is not None]
        out.append(Separation(name, auc(pos, neg), len(pos), len(neg)))
    return out


__all__ = [
    "CELL_SIZE_M",
    "CellBox",
    "Separation",
    "around",
    "cell_at",
    "compare_scores",
    "matched_controls",
]

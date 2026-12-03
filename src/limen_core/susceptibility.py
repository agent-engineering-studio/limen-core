"""Does a susceptibility model hold on ground it has not seen? Spatial cross-validation.

Before a model of the static layers (slope, TWI, lithology, land cover)
replaces ``iffi_density`` in S, it has to tell landslide cells from the
others in areas it was not fitted on (#28). Cells next to each other are
alike: a random split puts a neighbour of every test cell in the training
set, and the AUC it reports is the map's memory, not the model's skill.

:func:`spatial_cv` splits the plane into square blocks of ``block_m``,
deals the blocks to ``folds`` folds, fits on the other folds (dropping the
training blocks within ``buffer_blocks`` of a test block) and scores the
held-out ones; the AUC is :func:`limen_core.verification.auc`. Run the
model in place today (``fixed(score)``, which fits nothing) on the same
folds to have the number a new model must beat.

:func:`block_bootstrap` gives the pooled AUC an interval by resampling the
held-out blocks (not the cells, which are not independent), and the
interval of the difference between two models scored on the same folds.

:func:`frequency_ratio` is a model: per class of each factor (a lithology,
a band of slope from :func:`bins`), the share of landslide cells in it over
the share in the training area, shrunk towards 1 by ``prior`` cells; the
score of a cell is the sum of the logarithms of its classes' ratios, the
classic frequency-ratio susceptibility index (e.g. Lee and Pradhan, 2007,
*Landslides* 4, 33-41). A table anyone can read, with no dependency.

This module measures; it does not choose. No result of it is in the
weights of the engine, and none should be until it is published with its
data. Pure functions, no I/O, nothing random but the ``seed``.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from limen_core.verification import auc


@dataclass(frozen=True, slots=True)
class Fold:
    """One held-out fold: its AUC and what it rests on."""

    index: int
    #: The AUC on the held-out cells; ``None`` without a case or a control scored.
    auc: float | None
    blocks: int
    train: int
    cases: int
    controls: int
    #: Held-out rows the model gave no score (left out of the AUC).
    unscored: int


@dataclass(frozen=True, slots=True)
class HeldOut:
    """One row as the fold that held it out scored it."""

    #: The row's position in the ``rows`` given to :func:`spatial_cv`.
    index: int
    block: tuple[int, int]
    fold: int
    label: bool
    #: ``None`` when the model gave no score (``None``, NaN).
    score: float | None


@dataclass(frozen=True, slots=True)
class SpatialCV:
    """The folds, and the AUC of every held-out score pooled."""

    folds: tuple[Fold, ...]
    #: The AUC over the held-out scores of every fold together; ``None`` without both.
    pooled_auc: float | None
    block_m: float
    buffer_blocks: int
    #: Every row as its fold scored it, in the order of ``rows``.
    held_out: tuple[HeldOut, ...] = field(default=(), repr=False)

    @property
    def fold_aucs(self) -> list[float]:
        """The AUCs of the folds that have one."""
        return [f.auc for f in self.folds if f.auc is not None]


def block_of(x: float, y: float, block_m: float) -> tuple[int, int]:
    """The block of side ``block_m`` that holds ``(x, y)`` (metres of a projected CRS)."""
    if block_m <= 0:
        raise ValueError(f"block_m must be > 0, got {block_m}")
    return math.floor(x / block_m), math.floor(y / block_m)


def fixed[R](
    score: Callable[[R], float | None],
) -> Callable[[Sequence[R]], Callable[[R], float | None]]:
    """A "fit" that learns nothing: the same score on every fold (a baseline)."""

    def fit(_train: Sequence[R]) -> Callable[[R], float | None]:
        return score

    return fit


def spatial_cv[R](
    rows: Sequence[R],
    *,
    position: Callable[[R], tuple[float, float]],
    label: Callable[[R], bool],
    fit: Callable[[Sequence[R]], Callable[[R], float | None]],
    block_m: float,
    folds: int = 5,
    buffer_blocks: int = 0,
    seed: int = 0,
) -> SpatialCV:
    """Cross-validate ``fit`` by blocks of space.

    ``position`` gives a row's ``(x, y)`` in metres of a projected CRS
    (EPSG:3035 for the EEA grid), ``label`` whether it is a landslide cell,
    ``fit`` the model trained on a list of rows. The blocks are shuffled with
    ``seed`` and dealt in turn to ``folds`` folds. A training row whose block
    is within ``buffer_blocks`` (in blocks, either axis) of a held-out block
    is left out of that fold's training. A score of ``None`` or NaN is left
    out of the AUC and counted in ``unscored``.
    """
    if folds < 2:
        raise ValueError(f"folds must be at least 2, got {folds}")
    if buffer_blocks < 0:
        raise ValueError(f"buffer_blocks must be >= 0, got {buffer_blocks}")
    block = [block_of(*position(r), block_m) for r in rows]
    blocks = sorted(set(block))
    if len(blocks) < folds:
        raise ValueError(f"{len(blocks)} blocks cannot make {folds} folds")
    random.Random(seed).shuffle(blocks)
    fold_of = {b: i % folds for i, b in enumerate(blocks)}

    out: list[Fold] = []
    all_cases: list[float] = []
    all_controls: list[float] = []
    held_out: list[HeldOut] = []
    for k in range(folds):
        held = {b for b in blocks if fold_of[b] == k}
        near = {
            (bx + i, by + j)
            for bx, by in held
            for i in range(-buffer_blocks, buffer_blocks + 1)
            for j in range(-buffer_blocks, buffer_blocks + 1)
        }
        train = [r for r, b in zip(rows, block, strict=True) if b not in near]
        test = [i for i, b in enumerate(block) if b in held]
        model = fit(train)
        cases: list[float] = []
        controls: list[float] = []
        unscored = 0
        for i in test:
            s = model(rows[i])
            y = bool(label(rows[i]))
            if s is None or not math.isfinite(s):
                unscored += 1
                held_out.append(HeldOut(i, block[i], k, y, None))
                continue
            held_out.append(HeldOut(i, block[i], k, y, float(s)))
            (cases if y else controls).append(float(s))
        all_cases += cases
        all_controls += controls
        out.append(
            Fold(
                k, auc(cases, controls), len(held), len(train), len(cases), len(controls), unscored
            )
        )
    held_out.sort(key=lambda h: h.index)
    return SpatialCV(
        tuple(out), auc(all_cases, all_controls), block_m, buffer_blocks, tuple(held_out)
    )


# --------------------------------------------------------------------------- intervals


@dataclass(frozen=True, slots=True)
class BlockInterval:
    """A pooled AUC (or a difference of two) and its block-bootstrap interval."""

    #: The AUC, or ``AUC - AUC of versus``; ``None`` without a case or a control.
    auc: float | None
    low: float | None
    high: float | None
    blocks: int
    cases: int
    controls: int
    resamples: int
    level: float


def _pooled(rows: Sequence[HeldOut]) -> float | None:
    return auc(
        (h.score for h in rows if h.label and h.score is not None),
        (h.score for h in rows if not h.label and h.score is not None),
    )


def block_bootstrap(
    cv: SpatialCV,
    *,
    versus: SpatialCV | None = None,
    where: Callable[[int], bool] | None = None,
    resamples: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> BlockInterval:
    """The pooled held-out AUC of ``cv``, with a percentile interval over its blocks.

    The held-out blocks are drawn with replacement, as many as there are,
    and each draw brings all its rows: the cells of a block are alike, and
    drawing them one by one would make the interval too narrow. With
    ``versus`` (another model on the same rows and folds) the answer is the
    difference ``AUC(cv) - AUC(versus)`` on the same draws. ``where`` keeps
    the rows whose index it accepts (a stratum). Rows without a score are
    left out, of both models when ``versus`` is given.
    """
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    mine = [h for h in cv.held_out if where is None or where(h.index)]
    other: list[HeldOut] = []
    if versus is not None:
        other = [h for h in versus.held_out if where is None or where(h.index)]
        if [(h.index, h.block) for h in mine] != [(h.index, h.block) for h in other]:
            raise ValueError("versus must hold out the same rows in the same blocks")
        both = [
            (a, b)
            for a, b in zip(mine, other, strict=True)
            if a.score is not None and b.score is not None
        ]
        mine, other = [a for a, _ in both], [b for _, b in both]
    else:
        mine = [h for h in mine if h.score is not None]
    by_block: dict[tuple[int, int], list[int]] = {}
    for i, h in enumerate(mine):
        by_block.setdefault(h.block, []).append(i)
    blocks = sorted(by_block)

    def measure(picked: Sequence[int]) -> float | None:
        a = _pooled([mine[i] for i in picked])
        if versus is None or a is None:
            return a
        b = _pooled([other[i] for i in picked])
        return None if b is None else a - b

    n_cases = sum(1 for h in mine if h.label)
    n_controls = len(mine) - n_cases
    point = measure(range(len(mine)))
    if point is None:
        return BlockInterval(None, None, None, len(blocks), n_cases, n_controls, resamples, level)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(resamples):
        picked = [i for b in rng.choices(blocks, k=len(blocks)) for i in by_block[b]]
        d = measure(picked)
        if d is not None:
            draws.append(d)
    draws.sort()
    tail = (1 - level) / 2
    low = draws[max(0, math.floor(tail * len(draws)))]
    high = draws[min(len(draws) - 1, math.ceil((1 - tail) * len(draws)) - 1)]
    return BlockInterval(point, low, high, len(blocks), n_cases, n_controls, resamples, level)


# --------------------------------------------------------------------------- the model


def bins(edges: Sequence[float]) -> Callable[[float | None], str | None]:
    """The class of a value between increasing ``edges``: ``"10-15"``, ``"<0"``, ``">=45"``.

    ``None`` and NaN are ``None`` (unknown), not a class.
    """
    cuts = [float(e) for e in edges]
    if not cuts or any(b <= a for a, b in itertools.pairwise(cuts)):
        raise ValueError(f"edges must be strictly increasing and not empty, got {list(edges)}")

    def of(value: float | None) -> str | None:
        if value is None or not math.isfinite(value):
            return None
        if value < cuts[0]:
            return f"<{cuts[0]:g}"
        for lo, hi in itertools.pairwise(cuts):
            if value < hi:
                return f"{lo:g}-{hi:g}"
        return f">={cuts[-1]:g}"

    return of


@dataclass(frozen=True, slots=True)
class FrequencyRatio:
    """The frequency ratio of every class of every factor, from the training cells."""

    #: Factor → class → ratio (1 = as landslide-prone as the training area).
    ratios: Mapping[str, Mapping[str, float]]
    cases: int
    cells: int
    prior: float

    def contributions(self, classes: Mapping[str, str | None]) -> dict[str, float | None]:
        """``ln`` of the ratio of each factor's class; ``None`` when unknown or unseen."""
        out: dict[str, float | None] = {}
        for name, table in self.ratios.items():
            c = classes.get(name)
            ratio = None if c is None else table.get(c)
            out[name] = None if ratio is None else math.log(ratio)
        return out

    def score(self, classes: Mapping[str, str | None]) -> float | None:
        """The sum of the known contributions; ``None`` when no factor is known.

        An unknown factor adds nothing (``ln 1``): the cell is scored on the
        factors it has, and :meth:`contributions` says which.
        """
        known = [v for v in self.contributions(classes).values() if v is not None]
        return sum(known) if known else None


def frequency_ratio[R](
    rows: Sequence[R],
    *,
    label: Callable[[R], bool],
    factors: Mapping[str, Callable[[R], str | None]],
    prior: float = 1.0,
) -> FrequencyRatio:
    """Fit the frequency ratios of ``factors`` (row → class, ``None`` unknown) on ``rows``.

    The ratio of a class is ``((cases_k + prior·p) / (cells_k + prior)) / p``,
    ``p`` the share of landslide rows among those where the factor is known:
    the rate in the class over the rate in the area, with ``prior`` rows at
    the area's rate added to each class so that a class of three rows cannot
    weigh ``ln 0`` or ``ln 30``. A row with a factor unknown does not count
    for that factor; a factor known on no landslide row has no ratios.
    ``ValueError`` when ``rows`` hold no landslide, or nothing else.
    """
    if not math.isfinite(prior) or prior < 0:
        raise ValueError(f"prior must be >= 0, got {prior}")
    labels = [bool(label(r)) for r in rows]
    cases = sum(labels)
    if cases == 0 or cases == len(rows):
        raise ValueError(f"{cases} landslide rows of {len(rows)}: no ratio to fit")
    ratios: dict[str, dict[str, float]] = {}
    for name, of in factors.items():
        counts: dict[str, list[int]] = {}
        for r, y in zip(rows, labels, strict=True):
            c = of(r)
            if c is None:
                continue
            n = counts.setdefault(c, [0, 0])
            n[0] += int(y)
            n[1] += 1
        known = sum(n[1] for n in counts.values())
        p = sum(n[0] for n in counts.values()) / known if known else 0.0
        ratios[name] = (
            {c: ((k + prior * p) / (n + prior)) / p for c, (k, n) in sorted(counts.items())}
            if p > 0
            else {}
        )
    return FrequencyRatio(ratios, cases, len(rows), prior)


def frequency_ratio_fit[R](
    *,
    label: Callable[[R], bool],
    factors: Mapping[str, Callable[[R], str | None]],
    prior: float = 1.0,
) -> Callable[[Sequence[R]], Callable[[R], float | None]]:
    """:func:`frequency_ratio` as a ``fit`` for :func:`spatial_cv`."""

    def fit(train: Sequence[R]) -> Callable[[R], float | None]:
        model = frequency_ratio(train, label=label, factors=factors, prior=prior)

        def score(row: R) -> float | None:
            return model.score({name: of(row) for name, of in factors.items()})

        return score

    return fit


__all__ = [
    "BlockInterval",
    "Fold",
    "FrequencyRatio",
    "HeldOut",
    "SpatialCV",
    "bins",
    "block_bootstrap",
    "block_of",
    "fixed",
    "frequency_ratio",
    "frequency_ratio_fit",
    "spatial_cv",
]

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

This module measures; it does not choose. No result of it is in the
weights of the engine, and none should be until it is published with its
data. Pure functions, no I/O, nothing random but the ``seed``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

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
class SpatialCV:
    """The folds, and the AUC of every held-out score pooled."""

    folds: tuple[Fold, ...]
    #: The AUC over the held-out scores of every fold together; ``None`` without both.
    pooled_auc: float | None
    block_m: float
    buffer_blocks: int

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
    for k in range(folds):
        held = {b for b in blocks if fold_of[b] == k}
        near = {
            (bx + i, by + j)
            for bx, by in held
            for i in range(-buffer_blocks, buffer_blocks + 1)
            for j in range(-buffer_blocks, buffer_blocks + 1)
        }
        train = [r for r, b in zip(rows, block, strict=True) if b not in near]
        test = [r for r, b in zip(rows, block, strict=True) if b in held]
        model = fit(train)
        cases: list[float] = []
        controls: list[float] = []
        unscored = 0
        for r in test:
            s = model(r)
            if s is None or not math.isfinite(s):
                unscored += 1
                continue
            (cases if label(r) else controls).append(float(s))
        all_cases += cases
        all_controls += controls
        out.append(
            Fold(
                k, auc(cases, controls), len(held), len(train), len(cases), len(controls), unscored
            )
        )
    return SpatialCV(tuple(out), auc(all_cases, all_controls), block_m, buffer_blocks)


__all__ = ["Fold", "SpatialCV", "block_of", "fixed", "spatial_cv"]

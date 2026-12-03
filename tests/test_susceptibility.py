from __future__ import annotations

import random
from collections.abc import Callable, Sequence

import pytest

from limen_core.susceptibility import block_of, fixed, spatial_cv
from limen_core.verification import auc

Row = tuple[float, float, bool, float]  # x, y, landslide, feature


def _rows(n: int = 400, seed: int = 3) -> list[Row]:
    rnd = random.Random(seed)
    out: list[Row] = []
    for _ in range(n):
        x, y = rnd.uniform(0, 50_000), rnd.uniform(0, 50_000)
        slide = rnd.random() < 0.3
        out.append((x, y, slide, rnd.gauss(1.0 if slide else 0.0, 1.0)))
    return out


def _pos(r: Row) -> tuple[float, float]:
    return r[0], r[1]


def _label(r: Row) -> bool:
    return r[2]


def _feature(r: Row) -> float:
    return r[3]


def test_block_of() -> None:
    assert block_of(0.0, 0.0, 10_000) == (0, 0)
    assert block_of(9_999.9, 10_000.0, 10_000) == (0, 1)
    assert block_of(-1.0, 5.0, 10_000) == (-1, 0)
    with pytest.raises(ValueError, match="block_m"):
        block_of(0.0, 0.0, 0)


def test_a_fixed_score_scores_every_held_out_row_once() -> None:
    rows = _rows()
    cv = spatial_cv(
        rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=5, seed=1
    )
    assert len(cv.folds) == 5
    assert sum(f.cases + f.controls for f in cv.folds) == len(rows)
    assert sum(f.blocks for f in cv.folds) == 25
    # Pooled over the folds = the AUC of the whole sample, for a score that fits nothing.
    assert cv.pooled_auc == pytest.approx(
        auc([r[3] for r in rows if r[2]], [r[3] for r in rows if not r[2]])
    )
    assert cv.pooled_auc is not None and cv.pooled_auc > 0.6
    assert len(cv.fold_aucs) == 5
    same = spatial_cv(
        rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=5, seed=1
    )
    assert same == cv


def test_training_never_sees_the_held_out_blocks_nor_their_buffer() -> None:
    rows = _rows()
    seen: list[Sequence[Row]] = []

    def fit(train: Sequence[Row]) -> Callable[[Row], float | None]:
        seen.append(train)
        return _feature

    cv = spatial_cv(
        rows, position=_pos, label=_label, fit=fit, block_m=10_000, folds=5, buffer_blocks=1, seed=2
    )
    plain = spatial_cv(
        rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=5, seed=2
    )
    for fold, train in zip(cv.folds, seen, strict=True):
        assert fold.train == len(train)
    assert all(b.train < a.train for a, b in zip(plain.folds, cv.folds, strict=True))
    assert all(f.train + f.cases + f.controls == len(rows) for f in plain.folds)


def test_unscored_rows_are_left_out() -> None:
    rows = _rows(100)
    cv = spatial_cv(
        rows,
        position=_pos,
        label=_label,
        fit=fixed(lambda r: None if r[0] < 25_000 else r[3]),
        block_m=10_000,
        folds=2,
    )
    assert sum(f.unscored for f in cv.folds) == sum(1 for r in rows if r[0] < 25_000)


def test_too_few_blocks_or_folds() -> None:
    rows = _rows(50)
    with pytest.raises(ValueError, match="folds must be at least 2"):
        spatial_cv(rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=1)
    with pytest.raises(ValueError, match="cannot make"):
        spatial_cv(rows, position=_pos, label=_label, fit=fixed(_feature), block_m=1e9, folds=2)
    with pytest.raises(ValueError, match="buffer_blocks"):
        spatial_cv(
            rows,
            position=_pos,
            label=_label,
            fit=fixed(_feature),
            block_m=10_000,
            buffer_blocks=-1,
        )

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

import pytest

from limen_core.susceptibility import (
    bins,
    block_bootstrap,
    block_of,
    fixed,
    frequency_ratio,
    frequency_ratio_fit,
    spatial_cv,
)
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


# --------------------------------------------------------------------------- held out, intervals


def test_every_row_is_held_out_once_with_its_score() -> None:
    rows = _rows()
    cv = spatial_cv(
        rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=5, seed=1
    )
    assert [h.index for h in cv.held_out] == list(range(len(rows)))
    for h in cv.held_out:
        r = rows[h.index]
        assert h.label is r[2]
        assert h.score == r[3]
        assert h.block == block_of(r[0], r[1], 10_000)


def test_block_bootstrap_brackets_the_pooled_auc() -> None:
    rows = _rows(600)
    cv = spatial_cv(
        rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=5, seed=1
    )
    i = block_bootstrap(cv, resamples=200, seed=4)
    assert i.auc == pytest.approx(cv.pooled_auc)
    assert i.auc is not None and i.low is not None and i.high is not None
    assert i.low <= i.auc <= i.high
    assert i.low > 0.5
    assert i.blocks == 25
    assert i.cases + i.controls == len(rows)
    assert block_bootstrap(cv, resamples=200, seed=4) == i


def test_block_bootstrap_of_a_difference_and_of_a_stratum() -> None:
    rows = _rows(600)
    good = spatial_cv(
        rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=5, seed=1
    )
    noise = random.Random(9)
    coin = {r: noise.random() for r in rows}
    bad = spatial_cv(
        rows,
        position=_pos,
        label=_label,
        fit=fixed(lambda r: coin[r]),
        block_m=10_000,
        folds=5,
        seed=1,
    )
    d = block_bootstrap(good, versus=bad, resamples=200, seed=4)
    assert good.pooled_auc is not None and bad.pooled_auc is not None
    assert d.auc == pytest.approx(good.pooled_auc - bad.pooled_auc)
    assert d.low is not None and d.low > 0
    # Against itself the difference is 0 on every draw.
    same = block_bootstrap(good, versus=good, resamples=50)
    assert (same.auc, same.low, same.high) == (0.0, 0.0, 0.0)
    west = block_bootstrap(good, where=lambda i: rows[i][0] < 25_000, resamples=50)
    assert west.cases + west.controls == sum(1 for r in rows if r[0] < 25_000)
    # Other blocks: not comparable.
    other = spatial_cv(
        rows, position=_pos, label=_label, fit=fixed(_feature), block_m=5_000, folds=5, seed=1
    )
    with pytest.raises(ValueError, match="same rows"):
        block_bootstrap(good, versus=other)


def test_block_bootstrap_without_both_kinds_or_bad_arguments() -> None:
    rows: list[Row] = [(1.0, 1.0, True, 0.5), (20_000.0, 1.0, True, 0.7)]
    cv = spatial_cv(rows, position=_pos, label=_label, fit=fixed(_feature), block_m=10_000, folds=2)
    i = block_bootstrap(cv, resamples=10)
    assert (i.auc, i.low, i.high, i.cases, i.controls) == (None, None, None, 2, 0)
    with pytest.raises(ValueError, match="resamples"):
        block_bootstrap(cv, resamples=0)
    with pytest.raises(ValueError, match="level"):
        block_bootstrap(cv, level=1.0)


# --------------------------------------------------------------------------- the model


def test_bins() -> None:
    of = bins([5, 10, 15])
    values = (-1.0, 5.0, 9.99, 10.0, 15.0, 90.0)
    assert [of(v) for v in values] == ["<5", "5-10", "5-10", "10-15", ">=15", ">=15"]
    assert of(None) is None
    assert of(float("nan")) is None
    with pytest.raises(ValueError, match="increasing"):
        bins([5, 5])
    with pytest.raises(ValueError, match="increasing"):
        bins([])


Cell = tuple[float, float, bool, str | None, str | None]  # x, y, landslide, rock, steepness


def _rock(c: Cell) -> str | None:
    return c[3]


def _steep(c: Cell) -> str | None:
    return c[4]


def _slid(c: Cell) -> bool:
    return c[2]


def test_frequency_ratio_by_hand() -> None:
    # 10 cells, 4 landslides: clay 4 cells and 3 slides, limestone 6 cells and 1 slide.
    cells: list[Cell] = [
        *[(0.0, 0.0, True, "clay", "steep")] * 3,
        (0.0, 0.0, False, "clay", None),
        (0.0, 0.0, True, "limestone", "flat"),
        *[(0.0, 0.0, False, "limestone", "flat")] * 5,
    ]
    factors = {"rock": _rock, "steep": _steep}
    raw = frequency_ratio(cells, label=_slid, factors=factors, prior=0.0)
    assert (raw.cases, raw.cells) == (4, 10)
    assert raw.ratios["rock"]["clay"] == pytest.approx((3 / 4) / (4 / 10))
    assert raw.ratios["rock"]["limestone"] == pytest.approx((1 / 6) / (4 / 10))
    # "steep" is known on 9 cells, 4 of them slides.
    assert raw.ratios["steep"]["steep"] == pytest.approx(1.0 / (4 / 9))
    shrunk = frequency_ratio(cells, label=_slid, factors=factors, prior=2.0)
    p = 0.4
    assert shrunk.ratios["rock"]["clay"] == pytest.approx(((3 + 2 * p) / (4 + 2)) / p)
    assert 1.0 < shrunk.ratios["rock"]["clay"] < raw.ratios["rock"]["clay"]

    parts = raw.contributions({"rock": "clay", "steep": None})
    assert parts["rock"] == pytest.approx(math.log(raw.ratios["rock"]["clay"]))
    assert parts["steep"] is None
    assert raw.score({"rock": "clay", "steep": None}) == pytest.approx(math.log(15 / 8))
    assert raw.score({"rock": "basalt", "steep": None}) is None  # unseen and unknown
    assert raw.score({"rock": "clay", "steep": "steep"}) == pytest.approx(
        math.log(raw.ratios["rock"]["clay"]) + math.log(raw.ratios["steep"]["steep"])
    )


def test_frequency_ratio_needs_both_kinds() -> None:
    cells: list[Cell] = [(0.0, 0.0, True, "clay", None)] * 3
    with pytest.raises(ValueError, match="no ratio"):
        frequency_ratio(cells, label=_slid, factors={"rock": _rock})
    with pytest.raises(ValueError, match="prior"):
        frequency_ratio(cells, label=_slid, factors={"rock": _rock}, prior=-1)
    mixed: list[Cell] = [(0.0, 0.0, True, None, None), (0.0, 0.0, False, "clay", None)]
    model = frequency_ratio(mixed, label=_slid, factors={"rock": _rock})
    assert model.ratios == {"rock": {}}  # known only where nothing slid: no ratio


def test_a_frequency_ratio_fit_learns_on_held_out_blocks() -> None:
    rnd = random.Random(5)
    cells: list[Cell] = []
    for _ in range(1500):
        rock = rnd.choice(["clay", "limestone"])
        slide = rnd.random() < (0.5 if rock == "clay" else 0.1)
        cells.append((rnd.uniform(0, 50_000), rnd.uniform(0, 50_000), slide, rock, None))
    fit = frequency_ratio_fit(label=_slid, factors={"rock": _rock, "steep": _steep})
    cv = spatial_cv(
        cells,
        position=lambda c: (c[0], c[1]),
        label=_slid,
        fit=fit,
        block_m=10_000,
        folds=5,
        buffer_blocks=1,
        seed=3,
    )
    assert cv.pooled_auc is not None and cv.pooled_auc > 0.65
    assert all(h.score is not None for h in cv.held_out)

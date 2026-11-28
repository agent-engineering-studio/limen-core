from __future__ import annotations

from datetime import date

import pytest

from limen_core.cases import CellBox, around, cell_at, compare_scores, matched_controls


def test_the_cell_of_a_point() -> None:
    cell = cell_at(4_400_123.0, 2_000_999.9)
    assert cell == CellBox("1000m_E4400000_N2000000", 4_400_000, 2_000_000, 4_401_000, 2_001_000)
    assert cell_at(4_400_000.0, 2_001_000.0).id == "1000m_E4400000_N2001000"  # on an edge: the next
    assert cell_at(-1.0, -1.0).id == "1000m_E-1000_N-1000"
    with pytest.raises(ValueError, match="size_m must be > 0"):
        cell_at(1.0, 1.0, size_m=0)


def test_the_cells_around() -> None:
    ids = around(cell_at(500.0, 500.0))
    assert len(ids) == 9 and "1000m_E0_N0" in ids and "1000m_E-1000_N1000" in ids
    assert len(around(cell_at(500.0, 500.0), rings=2)) == 25
    assert around(cell_at(500.0, 500.0), rings=0) == {"1000m_E0_N0"}


def test_controls_take_the_date_of_their_case() -> None:
    grid = [cell_at(x * 1000.0 + 1, 1.0) for x in range(20)]
    cases = [(grid[0], date(2023, 5, 1)), (grid[10], date(2024, 8, 3))]
    controls = matched_controls(
        cases, grid, excluded=around(grid[0]) | around(grid[10]), per_case=3, seed=1
    )
    assert len(controls) == 6
    assert [d for _, d in controls] == [date(2023, 5, 1)] * 3 + [date(2024, 8, 3)] * 3
    banned = around(grid[0]) | around(grid[10])
    assert not any(c.id in banned for c, _ in controls)
    assert controls == matched_controls(cases, grid, excluded=banned, per_case=3, seed=1)


def test_never_the_same_pair_twice() -> None:
    grid = [cell_at(1.0, 1.0), cell_at(1001.0, 1.0)]
    same_day = [(cell_at(9001.0, 1.0), date(2023, 1, 1))] * 3
    controls = matched_controls(same_day, grid, excluded=(), per_case=1, seed=0)
    assert len(controls) == 2 and len(set(controls)) == 2  # the third case finds none left
    with pytest.raises(ValueError, match="per_case must be at least 1"):
        matched_controls(same_day, grid, excluded=(), per_case=0, seed=0)


def test_the_separation_of_a_score() -> None:
    cases: list[dict[str, float | None]] = [{"v": 3.0}, {"v": 4.0}, {"v": None}]
    controls: list[dict[str, float | None]] = [{"v": 1.0}, {"v": 2.0}, {"v": 3.0}]
    (perfect, flat) = compare_scores(
        cases, controls, {"v": lambda r: r["v"], "flat": lambda r: 0.0}
    )
    assert (perfect.cases, perfect.controls) == (2, 3)
    assert perfect.auc == pytest.approx(5.5 / 6)  # 3 against 3 is a tie, half
    assert flat.auc == 0.5
    (empty,) = compare_scores([], controls, {"v": lambda r: r["v"]})
    assert empty.auc is None and empty.cases == 0

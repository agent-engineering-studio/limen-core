from __future__ import annotations

import math

import numpy as np
import pytest

from limen_core.static_layers import twi as twi_of_point
from limen_core.terrain import (
    OUTLET,
    d8_receivers,
    fill_depressions,
    flow_accumulation,
    slope_deg,
    specific_catchment_area,
    twi,
    value_at,
)

DX = 10.0


def _plane(rows: int = 5, cols: int = 6, s: float = 0.1) -> np.ndarray:
    """A plane falling to the east with gradient ``s``."""
    x = np.arange(cols) * DX
    return np.tile(100.0 - s * x, (rows, 1))


def _valley(rows: int = 6, cols: int = 5, side: float = 1.0, along: float = 0.1) -> np.ndarray:
    """Two sides falling to the middle column, which falls to the south (row up)."""
    mid = cols // 2
    k = np.abs(np.arange(cols) - mid) * DX
    i = (rows - 1 - np.arange(rows)) * DX
    return 100.0 + side * k[None, :] + along * i[:, None]


def test_a_plane_drains_east_and_accumulates_column_by_column() -> None:
    dem = _plane()
    filled = fill_depressions(dem)
    assert np.array_equal(filled, dem)  # nothing to fill
    to = d8_receivers(filled, DX)
    rows, cols = dem.shape
    for r in range(rows):
        for k in range(cols - 1):
            assert to[r, k] == r * cols + k + 1
        assert to[r, cols - 1] == OUTLET
    acc = flow_accumulation(to)
    assert acc.tolist() == [[float(k + 1) for k in range(cols)]] * rows
    sca = specific_catchment_area(dem, DX)
    assert sca[2].tolist() == pytest.approx([(k + 1) * DX for k in range(cols)])


def test_the_slope_and_twi_of_a_plane() -> None:
    dem = _plane(s=0.1)
    slope = slope_deg(dem, DX)
    assert np.isnan(slope[0]).all() and np.isnan(slope[:, -1]).all()
    assert slope[1:-1, 1:-1] == pytest.approx(math.degrees(math.atan(0.1)))
    index = twi(dem, DX)
    for k in range(1, dem.shape[1] - 1):
        assert index[2, k] == pytest.approx(math.log((k + 1) * DX / 0.1))
        # The same as the point formula, given the same area and slope.
        assert index[2, k] == pytest.approx(twi_of_point((k + 1) * DX, slope[2, k]))
    assert np.isnan(index[0]).all()


def test_a_valley_gathers_its_sides_into_the_channel() -> None:
    dem = _valley()
    rows, cols = dem.shape
    acc = flow_accumulation(d8_receivers(fill_depressions(dem), DX))
    for i in range(rows):
        assert acc[i].tolist() == [1.0, 2.0, float(cols * (i + 1)), 2.0, 1.0]
    sca = specific_catchment_area(dem, DX)
    assert sca[rows - 1, cols // 2] == pytest.approx(rows * cols * DX)


def test_a_pit_is_filled_and_its_water_goes_on() -> None:
    dem = _plane(rows=5, cols=6)
    dem[2, 2] -= 5.0
    filled = fill_depressions(dem)
    assert (filled >= dem).all()
    assert filled[2, 2] > dem[2, 3]  # raised to its spill point, one ulp above it
    assert filled[2, 2] == pytest.approx(dem[2, 3])
    others = np.ones(dem.shape, dtype=bool)
    others[2, 2] = False
    assert np.array_equal(filled[others], dem[others])
    to = d8_receivers(filled, DX)
    acc = flow_accumulation(to)
    # Every cell ends in exactly one outlet: nothing is lost in the pit.
    assert acc[to == OUTLET].sum() == dem.size
    # Unfilled, the pit is an outlet and keeps what reaches it.
    raw = d8_receivers(dem, DX)
    assert raw[2, 2] == OUTLET
    assert to[2, 2] != OUTLET


def test_a_flat_drains_to_its_outlet() -> None:
    dem = np.full((4, 4), 50.0)
    dem[:, -1] = np.nan  # the east column has no data
    filled = fill_depressions(dem)
    assert np.isnan(filled[:, -1]).all()
    to = d8_receivers(filled, DX)
    acc = flow_accumulation(to, np.isfinite(dem))
    assert np.isnan(acc[:, -1]).all()
    assert np.nansum(acc[to == OUTLET]) == 12.0
    assert (to[:, -1] == OUTLET).all()
    # A flat cell has no slope: no index, unless a floor is given.
    assert np.isnan(twi(dem, DX)).all()
    floored = twi(dem, DX, min_slope_deg=0.1)
    assert math.isfinite(floored[1, 1])
    assert floored[1, 1] == pytest.approx(
        math.log(specific_catchment_area(dem, DX)[1, 1] / math.tan(math.radians(0.1)))
    )


def test_value_at() -> None:
    g = np.array([[1.0, np.nan]])
    assert value_at(g, 0, 0) == 1.0
    assert value_at(g, 0, 1) is None
    assert value_at(g, 1, 0) is None
    assert value_at(g, 0, -1) is None


def test_bad_input() -> None:
    with pytest.raises(ValueError, match="2-D"):
        fill_depressions(np.zeros(3))
    with pytest.raises(ValueError, match="cell_size"):
        d8_receivers(np.zeros((2, 2)), 0.0)
    with pytest.raises(ValueError, match="min_slope_deg"):
        twi(np.zeros((3, 3)), DX, min_slope_deg=0.0)
    with pytest.raises(ValueError, match="loop"):
        flow_accumulation(np.array([[1, 0]]))
    with pytest.raises(ValueError, match="shape"):
        flow_accumulation(np.array([[OUTLET, 0]]), np.array([True]))
    assert np.isnan(slope_deg(np.zeros((2, 5)), DX)).all()

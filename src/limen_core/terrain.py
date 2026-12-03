"""Upslope area, slope and the topographic wetness index of a DEM (#28).

:func:`limen_core.static_layers.twi` takes the specific catchment area from
outside; this module computes it from an elevation grid. Pure functions over
``numpy`` arrays (the ``dem`` extra: ``pip install "limen-core[dem]"``), no
I/O: reading a DEM (TINITALY, 10 m, ``benchmarks/susceptibility.py``) is the
caller's.

The steps, each its own function:

1. :func:`fill_depressions`, the Priority-Flood+ε of Barnes, Lehman and Mulla
   (2014, *Computers & Geosciences* 62, 117-127): every pit is raised to its
   spill height, and every flat cell (a filled pit, a lake, a plain with equal
   values) a step of one floating-point ulp above the cell it is reached from,
   so that every cell has a strictly lower neighbour on a path to the edge.
   The raise is of the order of 1e-11 m: the slope used for the index is
   still that of the DEM as given.
2. :func:`d8_receivers`: each cell drains to the one of its eight neighbours
   with the steepest drop (O'Callaghan and Mark, 1984), the drop divided by
   the distance (one cell or √2). A tie goes to the first neighbour in the
   order NW, N, NE, W, E, SW, S, SE. A cell with no lower neighbour drains
   off the grid: only cells on the edge, or next to a cell without data, can
   be so after step 1.
3. :func:`flow_accumulation`: the cells that drain through each cell, itself
   included.
4. :func:`specific_catchment_area`: that count times the cell area, per unit
   of contour width; the width is one cell side (the usual D8 choice). D8
   sends all the flow one way: on a divergent slope it concentrates it, and
   D-infinity (Tarboton, 1997) would spread it. D8 is the one here.
5. :func:`slope_deg`: Horn's (1981) 3x3 slope of the DEM as given.
6. :func:`twi`: ``ln(a / tan β)`` (Beven and Kirkby, 1979).

**Missing is NaN in an array, and ``None`` out of it.** A cell without data
(NaN in the DEM) stays NaN in every output and drains nothing; the edge row
and column have no 3x3 window, so no slope and no index; a flat cell
(``tan β = 0``) has an infinite index, so NaN unless the caller gives a
``min_slope_deg`` floor. :func:`value_at` reads one cell as ``float | None``,
which is how a value leaves this module for ``StaticFactors``.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

Grid = NDArray[np.float64]

#: The eight neighbours, as (row, column) steps, in the order a tie is broken.
NEIGHBOURS: Final = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
#: :func:`d8_receivers` for a cell that drains off the grid, or has no data.
OUTLET: Final = -1


def _grid(dem: ArrayLike) -> Grid:
    z = np.array(dem, dtype=np.float64, copy=True)
    if z.ndim != 2 or z.shape[0] < 1 or z.shape[1] < 1:
        raise ValueError(f"a DEM is a 2-D grid, got shape {z.shape}")
    return z


def _check_cell(cell_size: float) -> None:
    if not math.isfinite(cell_size) or cell_size <= 0:
        raise ValueError(f"cell_size must be a positive number of metres, got {cell_size}")


def fill_depressions(dem: ArrayLike) -> Grid:
    """The DEM with its pits filled and its flats tilted by one ulp a step.

    Priority-Flood+ε: the cells on the edge of the grid, and those next to a
    cell without data, are the outlets; from the lowest one reached so far,
    each neighbour not yet reached keeps its height if it is higher, else is
    raised to the next float above it. NaN stays NaN. No cell is lowered.
    """
    z = _grid(dem)
    rows, cols = z.shape
    flat: list[float] = z.ravel().tolist()
    valid = np.isfinite(z)
    padded = np.pad(valid, 1, constant_values=False)
    ring = np.zeros_like(valid)
    for dr, dc in NEIGHBOURS:
        ring |= ~padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
    seeds = np.flatnonzero(valid & ring)
    closed = bytearray((~valid).ravel().astype(np.uint8).tobytes())
    heap: list[tuple[float, int]] = []
    for i in seeds.tolist():
        closed[i] = 1
        heap.append((flat[i], i))
    heapq.heapify(heap)
    up = math.inf
    while heap:
        zc, c = heapq.heappop(heap)
        r, k = divmod(c, cols)
        for dr, dc in NEIGHBOURS:
            rr, kk = r + dr, k + dc
            if not (0 <= rr < rows and 0 <= kk < cols):
                continue
            n = rr * cols + kk
            if closed[n]:
                continue
            closed[n] = 1
            zn = flat[n]
            if zn <= zc:
                zn = math.nextafter(zc, up)
                flat[n] = zn
            heapq.heappush(heap, (zn, n))
    return np.asarray(flat, dtype=np.float64).reshape(rows, cols)


def d8_receivers(dem: ArrayLike, cell_size: float) -> NDArray[np.int64]:
    """The flat index of the cell each cell drains to, or :data:`OUTLET`.

    Run it on :func:`fill_depressions`' output: on a raw DEM a pit or a flat
    is an outlet too, and the flow stops there.
    """
    _check_cell(cell_size)
    z = _grid(dem)
    rows, cols = z.shape
    padded = np.pad(z, 1, constant_values=np.nan)
    best = np.zeros((rows, cols), dtype=np.float64)
    receiver = np.full((rows, cols), OUTLET, dtype=np.int64)
    r_idx, c_idx = np.indices((rows, cols))
    with np.errstate(invalid="ignore"):
        for dr, dc in NEIGHBOURS:
            neighbour = padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
            distance = cell_size * (math.sqrt(2.0) if dr and dc else 1.0)
            drop = (z - neighbour) / distance
            steeper = np.isfinite(drop) & (drop > best)
            best = np.where(steeper, drop, best)
            receiver = np.where(steeper, (r_idx + dr) * cols + (c_idx + dc), receiver)
    receiver[~np.isfinite(z)] = OUTLET
    return receiver


def flow_accumulation(receivers: ArrayLike, valid: ArrayLike | None = None) -> Grid:
    """How many cells drain through each cell, itself included.

    ``receivers`` as :func:`d8_receivers` gives them; ``valid`` the cells
    with data (all by default), NaN in the answer elsewhere. A loop in the
    receivers (not possible from :func:`d8_receivers`) is a ``ValueError``.
    """
    to = np.asarray(receivers, dtype=np.int64)
    shape = to.shape
    to = to.ravel()
    ok = np.ones(to.size, dtype=bool) if valid is None else np.asarray(valid, bool).ravel()
    if ok.size != to.size:
        raise ValueError("valid and receivers must have the same shape")
    to = np.where(ok, to, OUTLET)
    acc = ok.astype(np.float64)
    drains = to >= 0
    pending = np.bincount(to[drains], minlength=to.size)
    front = np.flatnonzero(ok & (pending == 0))
    done = 0
    while front.size:
        done += front.size
        down = to[front]
        keep = down >= 0
        front, down = front[keep], down[keep]
        np.add.at(acc, down, acc[front])
        np.subtract.at(pending, down, 1)
        front = np.unique(down[pending[down] == 0])
    if done != int(ok.sum()):
        raise ValueError("the receivers hold a loop: some cells never drain")
    acc[~ok] = np.nan
    return acc.reshape(shape)


def specific_catchment_area(dem: ArrayLike, cell_size: float) -> Grid:
    """The upslope area per unit of contour width (m²/m), by D8 on the filled DEM.

    ``cell count * cell_size² / cell_size``: a cell that nothing drains into
    has ``cell_size``.
    """
    _check_cell(cell_size)
    z = _grid(dem)
    filled = fill_depressions(z)
    acc = flow_accumulation(d8_receivers(filled, cell_size), np.isfinite(z))
    return acc * cell_size


def slope_deg(dem: ArrayLike, cell_size: float) -> Grid:
    """Horn's slope in degrees; NaN on the edge and next to a cell without data."""
    _check_cell(cell_size)
    z = _grid(dem)
    rows, cols = z.shape
    out = np.full((rows, cols), np.nan)
    if rows < 3 or cols < 3:
        return out

    def w(dr: int, dc: int) -> Grid:
        return z[1 + dr : rows - 1 + dr, 1 + dc : cols - 1 + dc]

    dzdx = ((w(-1, 1) + 2 * w(0, 1) + w(1, 1)) - (w(-1, -1) + 2 * w(0, -1) + w(1, -1))) / (
        8 * cell_size
    )
    dzdy = ((w(1, -1) + 2 * w(1, 0) + w(1, 1)) - (w(-1, -1) + 2 * w(-1, 0) + w(-1, 1))) / (
        8 * cell_size
    )
    out[1:-1, 1:-1] = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    return out


def twi(dem: ArrayLike, cell_size: float, *, min_slope_deg: float | None = None) -> Grid:
    """The topographic wetness index ``ln(a / tan β)`` of every cell.

    ``a`` from :func:`specific_catchment_area`, ``β`` from :func:`slope_deg`.
    A flat cell is NaN, unless ``min_slope_deg`` gives the floor of its
    slope: then ``tan`` of the floor is used where the slope is below it.
    """
    if min_slope_deg is not None and not 0.0 < min_slope_deg < 90.0:
        raise ValueError(f"min_slope_deg must be in (0, 90), got {min_slope_deg}")
    a = specific_catchment_area(dem, cell_size)
    beta = slope_deg(dem, cell_size)
    if min_slope_deg is not None:
        beta = np.where(beta < min_slope_deg, min_slope_deg, beta)
    tan = np.tan(np.radians(beta))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(a / tan)
    out[~np.isfinite(out)] = np.nan
    return np.asarray(out, dtype=np.float64)


def value_at(grid: Any, row: int, col: int) -> float | None:
    """One cell of a grid as ``float``, ``None`` off the grid or without a value."""
    a = np.asarray(grid)
    if not (0 <= row < a.shape[0] and 0 <= col < a.shape[1]):
        return None
    v = float(a[row, col])
    return v if math.isfinite(v) else None


__all__ = [
    "NEIGHBOURS",
    "OUTLET",
    "d8_receivers",
    "fill_depressions",
    "flow_accumulation",
    "slope_deg",
    "specific_catchment_area",
    "twi",
    "value_at",
]

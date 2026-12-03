"""Do the as-of motion features of EGMS tell slow-landslide cells apart? (#42)

The network lives here, and only here: this script reads the data, the
measure is :mod:`limen_core.motion_benchmark` (pure, tested with fakes).

For one small area (``--box``, degrees, and ``--area``, the IdroGEO open-data
file of its province or region):

1. **Cases.** The 1 km cells inside the IFFI polygons of slow movements
   (``frane_poly`` and ``dgpv_poly``, ``is_slow``), read as of ``--as-of``;
   and the cells of the dated slow landslides (``ispra_idrogeo.dated``,
   known to the day and to within ``--max-position-m``), each read as of
   its day.
2. **Controls.** Cells of the same tiles with EGMS points and no IFFI
   landslide of any kind within one ring of cells, ``--controls-per-case``
   per case, each read as of the day of its case.
3. **Features**, as of the row's day, nothing after it:
   ``egms_client.asof.Series.before`` (velocity before the day, its change
   from the long term, in mm/year and in units of noise, the share of points
   that changed) and ``egms_client.analysis.trend_change`` fitted on the
   series before the day (share of points with a change of slope, its size,
   the strongest evidence). The long-term velocity alone is the baseline.
4. **Strata.** Region (``--area``), EGMS reliability of the cell
   (``egms_client.reliability.trust`` on the L3 GeoTIFFs: reliable,
   unreliable, not measured) and kind of case (IFFI polygon or dated).
5. **The measure.** AUC with a 95 % bootstrap interval, per feature and
   stratum. Only an interval wholly above 0.5 beats chance.

Needs the full L3 series of the vertical component (the ~250 MB CSV of each
tile) in ``--data``; ``--fetch`` downloads the missing tiles with
``egms_client.offline.init`` (a CLMS service key in ``EGMS_SERVICE_KEY`` or
``EGMS_SERVICE_KEY_FILE``). Without them the script stops and says so.

    uv run --group measure python benchmarks/egms_motion.py \\
        --box 10.9 44.2 11.1 44.35 --area emilia-romagna --data $DATA_ROOT/egms-client \\
        --out egms-motion.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from limen_core.cases import CellBox, around, cell_at, matched_controls
from limen_core.motion_benchmark import (
    PointTrend,
    Row,
    benchmark,
    cells_in_polygon,
    feature,
    is_slow,
    reliability_stratum,
    trend_features,
)

#: The EGMS release this reads: 9 December 2020 to 19 November 2025.
FIRST, LAST = date(2020, 12, 9), date(2025, 11, 19)

SCORES = {
    "|velocity_before|": feature("velocity_before", abs),
    "sinking before (-velocity_before)": feature("velocity_before", lambda v: -v),
    "|change|": feature("change", abs),
    "|change_z|": feature("change_z", abs),
    "share_changed": feature("share_changed"),
    "trend_change: share_broken": feature("share_broken"),
    "trend_change: |change| of broken points": feature("abs_change_broken"),
    "trend_change: max delta_bic": feature("max_delta_bic"),
    "baseline: |velocity_long|": feature("velocity_long", abs),
}


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--box", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    p.add_argument("--area", required=True, help="IdroGEO open-data area: a province or region")
    p.add_argument("--data", type=Path, default=_default_data())
    p.add_argument("--fetch", action="store_true", help="download missing tiles (CLMS key)")
    p.add_argument("--as-of", type=date.fromisoformat, default=LAST - timedelta(days=1))
    p.add_argument("--window-days", type=int, default=180)
    p.add_argument("--min-points", type=int, default=3)
    p.add_argument("--min-acquisitions", type=int, default=10)
    p.add_argument("--z", type=float, default=2.0)
    p.add_argument("--max-position-m", type=int, default=1_000)
    p.add_argument("--controls-per-case", type=int, default=5)
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--no-trend", action="store_true", help="skip trend_change (slow)")
    p.add_argument("--out", type=Path, help="write the results and the rows here, as JSON")
    return p.parse_args(argv)


def _default_data() -> Path:
    root = os.environ.get("DATA_ROOT")
    return Path(root) / "egms-client" if root else Path("data/egms-client")


# --------------------------------------------------------------------------- EGMS


def _tiles(box: Sequence[float]) -> list[tuple[int, int]]:
    from egms_client.archive import tiles_for_bounds
    from egms_client.mosaic import lonlat_to_laea

    return tiles_for_bounds(*lonlat_to_laea(*box))


def _files(data: Path, tile: tuple[int, int], suffix: str) -> list[Path]:
    from egms_client.archive import tile_id

    found = sorted(data.glob(f"EGMS_L3_{tile_id(tile)}_100km_U_*{suffix}"))
    # `*.attributes.csv` has no dates (egms init --keep attributes): it is not
    # the time series, and taking it for one skipped the download.
    return [f for f in found if not f.name.endswith(".attributes.csv")]


async def _fetch(data: Path, box: Sequence[float]) -> None:
    from egms_client.offline import init

    try:
        result = await init(data, bbox=tuple(box), components=("U",), keep=("tiff", "csv"))
    except LookupError as e:  # no CLMS service key
        raise SystemExit(f"EGMS download not possible: {e}. Not run.") from None
    if not result.complete:
        raise SystemExit(f"EGMS download incomplete: {result.failed}")


# --------------------------------------------------------------------------- IdroGEO


async def _iffi(area: str) -> list[dict[str, Any]]:
    """The IFFI polygons (landslides and DGPV) of an open-data area, as GeoJSON features.

    Their coordinates are longitude/latitude: the open data are in the CRS the
    file names (UTM 32N, EPSG:32632, for the IdroGEO files), reprojected here.
    """
    from ispra_idrogeo import IdroGEO
    from ispra_idrogeo.sources import opendata

    out: list[dict[str, Any]] = []
    async with IdroGEO() as idrogeo:
        for layer in ("frane_poly", "dgpv_poly"):
            folder = await idrogeo.fetch(opendata(layer, area, fmt="geojson"))
            out += _features(Path(folder))
    return out


def _features(path: Path) -> list[dict[str, Any]]:
    files = [path] if path.is_file() else sorted(path.rglob("*"))
    out: list[dict[str, Any]] = []
    for f in files:
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                for name in z.namelist():
                    if name.endswith((".json", ".geojson")):
                        out += _to_lonlat(json.loads(z.read(name)))
        elif f.suffix in (".json", ".geojson"):
            out += _to_lonlat(json.loads(f.read_text(encoding="utf-8")))
    return out


def _crs(collection: dict[str, Any]) -> str:
    """The CRS a GeoJSON names (``urn:ogc:def:crs:EPSG::32632``), else WGS84."""
    name = str(((collection.get("crs") or {}).get("properties") or {}).get("name") or "")
    if "EPSG" in name.upper():
        return "EPSG:" + name.rsplit(":", 1)[-1]
    return "EPSG:4326"


def _to_lonlat(collection: dict[str, Any]) -> list[dict[str, Any]]:
    """The features of ``collection`` with their polygons in longitude/latitude."""
    features: list[dict[str, Any]] = collection.get("features") or []
    crs = _crs(collection)
    if crs in ("EPSG:4326", "EPSG:4258"):
        return features
    from pyproj import Transformer

    to_lonlat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def ring(points: list[list[float]]) -> list[list[float]]:
        xs, ys = to_lonlat.transform([p[0] for p in points], [p[1] for p in points])
        return [[x, y] for x, y in zip(xs, ys, strict=True)]

    out = []
    for f in features:
        geometry = f.get("geometry") or {}
        polygons = [[ring(r) for r in polygon] for polygon in _polygons(geometry)]
        out.append({**f, "geometry": {"type": "MultiPolygon", "coordinates": polygons}})
    return out


async def _dated(max_position_m: int) -> list[dict[str, Any]]:
    from ispra_idrogeo import IdroGEO
    from ispra_idrogeo.dated import dated_landslides

    async with IdroGEO() as idrogeo:
        found = await dated_landslides(
            idrogeo, since=FIRST, until=LAST, max_interval_days=1, drop_twins=True
        )
    return [d.as_dict() for d in found if d.position_m is None or d.position_m <= max_position_m]


def _code(props: dict[str, Any], *names: str) -> int | None:
    for n in names:
        v = props.get(n)
        if v not in (None, ""):
            try:
                return int(v)
            except (TypeError, ValueError):
                return None
    return None


def _polygons(geometry: dict[str, Any]) -> list[list[list[list[float]]]]:
    kind, coords = geometry.get("type"), geometry.get("coordinates") or []
    return [coords] if kind == "Polygon" else coords if kind == "MultiPolygon" else []


def _in_box(lon: float, lat: float, box: Sequence[float]) -> bool:
    return box[0] <= lon <= box[2] and box[1] <= lat <= box[3]


# --------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    from pyproj import Transformer

    to_laea = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    to_lonlat = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    tiles = _tiles(args.box)
    missing = [t for t in tiles if not _files(args.data, t, ".csv")]
    if missing and args.fetch:
        asyncio.run(_fetch(args.data, args.box))
        missing = [t for t in tiles if not _files(args.data, t, ".csv")]
    if missing:
        print(
            f"no L3 U time-series CSV for tiles {missing} in {args.data}: the as-of features "
            "need the full series (egms init --keep tiff,csv, a CLMS key). Not run.",
            file=sys.stderr,
        )
        return 2

    # Cases from IFFI polygons; every IFFI polygon keeps controls away.
    every: set[str] = set()
    case_cells: dict[str, tuple[CellBox, date, str]] = {}
    for f in asyncio.run(_iffi(args.area)):
        props = f.get("properties") or {}
        slow = is_slow(
            _code(props, "tipo_movimento", "tipo_movim"),
            _code(props, "velocita_1ord", "velocita_1"),
        )
        for polygon in _polygons(f.get("geometry") or {}):
            if not any(_in_box(lon, lat, args.box) for lon, lat, *_ in polygon[0]):
                continue
            rings = [[to_laea.transform(lon, lat) for lon, lat, *_ in ring] for ring in polygon]
            ids = cells_in_polygon(rings)
            every |= ids
            if slow:
                for cid in ids:
                    case_cells.setdefault(cid, (_box_of(cid), args.as_of, "iffi_polygon"))
    cases = list(case_cells.values())
    # Cases from dated slow landslides, as of their day.
    for d in asyncio.run(_dated(args.max_position_m)):
        if d.get("lon") is None or not _in_box(d["lon"], d["lat"], args.box):
            continue
        cell = cell_at(*to_laea.transform(d["lon"], d["lat"]))
        every.add(cell.id)
        day = date.fromisoformat(d["start"])
        if is_slow(d.get("movement")) and FIRST < day <= LAST:
            cases.append((cell, day, "dated"))
    print(f"{len(cases)} cases ({len(case_cells)} IFFI cells)", file=sys.stderr)

    from egms_client.analysis import trend_change
    from egms_client.asof import Series
    from egms_client.cells import Cell
    from egms_client.reliability import trust
    from egms_client.tables import read_csv

    near = set().union(*(around(_box_of(c)) for c in every)) if every else set()
    rows: list[Row] = []
    for tile in tiles:
        frame = read_csv(_files(args.data, tile, ".csv")[0])
        tiffs = [p for t in tiles for p in _files(args.data, t, ".tiff")]
        series = Series(frame)
        x0, y0 = tile[0] * 100_000.0, tile[1] * 100_000.0
        here = [
            (c, d, s)
            for c, d, s in cases
            if x0 <= c.minx < x0 + 100_000 and y0 <= c.miny < y0 + 100_000
        ]
        if not here:
            continue
        occupied = sorted(
            {cell_at(x, y) for x, y in zip(frame["easting"], frame["northing"], strict=True)},
            key=lambda c: c.id,
        )
        local = [c for c in occupied if _box_in(c, args.box, to_laea)]
        controls = matched_controls(
            [(c, d) for c, d, _ in here],
            local,
            excluded=near,
            per_case=args.controls_per_case,
            seed=args.seed,
        )
        todo = [(c, d, "case", s) for c, d, s in here] + [
            (c, d, "control", "control") for c, d in controls
        ]
        for cell, day, kind, source in todo:
            m = series.before(
                Cell(cell.id, cell.minx, cell.miny, cell.maxx, cell.maxy),
                day,
                window_days=args.window_days,
                min_points=args.min_points,
                min_acquisitions=args.min_acquisitions,
                z=args.z,
            )
            values: dict[str, float | None] = {
                k: v
                for k, v in asdict(m).items()
                if k in ("velocity_before", "velocity_long", "change", "change_z", "share_changed")
            }
            if not args.no_trend:
                values |= _trend(frame, cell, day, trend_change)
            lon, lat = to_lonlat.transform(cell.minx + 500.0, cell.miny + 500.0)
            score = trust(tiffs, lon, lat)
            strata = {
                "region": args.area,
                "reliability": reliability_stratum(None if score.velocity is None else score.score),
            }
            if kind == "case":
                strata["source"] = source
            rows.append(Row(cell, day, kind, strata, values))
        print(f"tile {tile}: {len(here)} cases, {len(controls)} controls", file=sys.stderr)

    results = benchmark(rows, SCORES, resamples=args.resamples, seed=args.seed)
    _print(results)
    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "args": {k: str(v) for k, v in vars(args).items()},
                    "results": [asdict(r) for r in results],
                    "rows": [
                        {
                            "cell": r.cell.id,
                            "as_of": r.as_of.isoformat(),
                            "kind": r.kind,
                            **r.strata,
                            **r.features,
                        }
                        for r in rows
                    ],
                },
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
    return 0


def _box_of(cell_id: str) -> CellBox:
    """The cell of an id ``1000m_E4400000_N2000000``."""
    size, east, north = cell_id.split("_")
    s = float(size.removesuffix("m"))
    return cell_at(float(east[1:]) + s / 2, float(north[1:]) + s / 2, size_m=s)


def _box_in(cell: CellBox, box: Sequence[float], to_laea: Any) -> bool:
    minx, miny = to_laea.transform(box[0], box[1])
    maxx, maxy = to_laea.transform(box[2], box[3])
    return minx <= cell.minx <= maxx and miny <= cell.miny <= maxy


def _trend(frame: Any, cell: CellBox, day: date, trend_change: Any) -> dict[str, float | None]:
    """The trend_change features of a cell, fitted on the series before ``day`` only."""
    inside = frame[
        (frame["easting"] >= cell.minx)
        & (frame["easting"] < cell.maxx)
        & (frame["northing"] >= cell.miny)
        & (frame["northing"] < cell.maxy)
    ]
    empty: dict[str, float | None] = {
        "share_broken": None,
        "abs_change_broken": None,
        "max_delta_bic": None,
    }
    if inside.empty:
        return empty
    try:
        table = trend_change(inside, end=day - timedelta(days=1))
    except ValueError:  # too short a series before the day
        return empty
    return trend_features(_point_trends(table.to_dict("records")), as_of=day)


def _point_trends(records: Iterable[dict[str, Any]]) -> list[PointTrend]:
    out = []
    for r in records:
        bp = r.get("breakpoint")
        out.append(
            PointTrend(
                None if bp is None or bp != bp else date.fromisoformat(str(bp)[:10]),
                None if r.get("change") != r.get("change") else r.get("change"),
                None if r.get("delta_bic") != r.get("delta_bic") else r.get("delta_bic"),
            )
        )
    return out


def _print(results: Iterable[Any]) -> None:
    for r in results:
        i = r.interval
        text = "n/a" if i.auc is None else f"{i.auc:.3f} [{i.low:.3f}, {i.high:.3f}]"
        print(
            f"{r.stratum}={r.value:<14} AUC {text:<22} {r.feature}  "
            f"({i.cases} cases, {i.controls} controls; unmeasured {r.unmeasured})"
        )


if __name__ == "__main__":
    raise SystemExit(main())

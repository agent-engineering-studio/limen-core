"""Does ground motion read *before* a landslide tell its cell from the others?

The measure egms-client asked for before it publishes "ground motion as of a
date" (``egms_client.asof``). For each dated landslide inside the EGMS window,
known to the day and to within ``--max-position-m``, the 1 km cell it falls
in is a case, read as of the landslide's day. Controls are cells of the same
tile with EGMS points and no dated landslide within one cell, each read as of
the day of a case. Then, for each feature, the AUC: how often a case scores
higher than a control.

Needs the full L3 series of the tiles (the 250 MB CSV per tile, the vertical
component ``U``), downloaded beforehand:

    egms init ... --keep tiff,csv        (or EgmsArchive.fetch_tile(keep=("tiff", "csv")))

and runs:

    uv run --group measure python tools/measure_motion_asof.py --tiles /data/egms/L3-U \\
        --out motion-asof.csv

It reads the dated landslides from IdroGEO (no key), or from ``--landslides``,
a JSON list of ``DatedLandslide.as_dict()`` rows. The instant of a landslide
is ``ispra_idrogeo.dated.instant_utc``: its time read as Europe/Rome, or the
next local midnight after its day; the row is read as of that UTC day, and an
acquisition on that day does not count.

What it prints is a measure, not a verdict: an AUC near 0.5 says the feature
does not tell the cells apart *in this sample*.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from egms_client.asof import MotionBefore, Series
from egms_client.cells import Cell
from egms_client.tables import read_csv
from ispra_idrogeo.dated import instant_utc
from pyproj import Transformer

from limen_core.cases import CellBox, around, cell_at, compare_scores, matched_controls

#: The EGMS release this measure reads: 9 December 2020 to 19 November 2025.
FIRST, LAST = date(2020, 12, 9), date(2025, 11, 19)


async def _landslides_from_idrogeo(max_position_m: int) -> list[dict[str, Any]]:
    from ispra_idrogeo import IdroGEO
    from ispra_idrogeo.dated import dated_landslides

    async with IdroGEO() as idrogeo:
        found = await dated_landslides(
            idrogeo, since=FIRST, until=LAST, max_interval_days=1, drop_twins=True
        )
    return [d.as_dict() for d in found if d.position_m is None or d.position_m <= max_position_m]


def _tile_box(path: Path) -> tuple[float, float, float, float]:
    """The 100 km square of a tile from its name: ``EGMS_L3_E44N20_100km_U_...``."""
    part = next(p for p in path.stem.split("_") if p.startswith("E") and "N" in p)
    east, north = part[1:].split("N")
    x, y = int(east) * 100_000.0, int(north) * 100_000.0
    return x, y, x + 100_000.0, y + 100_000.0


def _row(kind: str, tile: str, m: MotionBefore) -> dict[str, Any]:
    return {
        "kind": kind,
        "tile": tile,
        **{k: v for k, v in asdict(m).items() if k != "reasons"},
        "reasons": "|".join(m.reasons),
    }


def _abs(v: float | None) -> float | None:
    return None if v is None else abs(v)


def _neg(v: float | None) -> float | None:
    return None if v is None else -v


SCORES = {
    "speed before the date (|velocity_before|)": lambda r: _abs(r.velocity_before),
    "sinking before the date (-velocity_before)": lambda r: _neg(r.velocity_before),
    "change from the long term (|change|)": lambda r: _abs(r.change),
    "change in units of noise (|change_z|)": lambda r: _abs(r.change_z),
    "share of points that changed": lambda r: r.share_changed,
    "long-term speed only (|velocity_long|)": lambda r: _abs(r.velocity_long),
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tiles", type=Path, required=True, help="folder of EGMS L3 U CSV tiles")
    parser.add_argument("--landslides", type=Path, help="JSON list of dated landslides")
    parser.add_argument("--window-days", type=int, nargs="+", default=[180, 365])
    parser.add_argument("--min-points", type=int, default=3)
    parser.add_argument("--min-acquisitions", type=int, default=10)
    parser.add_argument("--max-position-m", type=int, default=1_000)
    parser.add_argument("--controls-per-case", type=int, default=5)
    parser.add_argument("--z", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--out", type=Path, help="write every row here, as CSV")
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="more landslides to keep controls away from: JSON lists of {lon, lat} or of "
        "[lon, lat], or GeoJSON FeatureCollections of points (every IFFI point, dated or not)",
    )
    args = parser.parse_args(argv)

    rows = (
        json.loads(args.landslides.read_text(encoding="utf-8"))
        if args.landslides
        else asyncio.run(_landslides_from_idrogeo(args.max_position_m))
    )
    to_laea = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    every: list[CellBox] = []  # where any dated landslide is, to keep controls away
    cases: list[tuple[CellBox, date]] = []
    for r in rows:
        if r.get("lon") is None or r.get("lat") is None:
            continue
        x, y = to_laea.transform(r["lon"], r["lat"])
        cell = cell_at(x, y)
        every.append(cell)
        day = instant_utc(r).date()
        if FIRST < day <= LAST and r.get("interval_days") == 1:
            cases.append((cell, day))
    for path in args.exclude:
        for lon, lat in _points(json.loads(path.read_text(encoding="utf-8"))):
            x, y = to_laea.transform(lon, lat)
            every.append(cell_at(x, y))
    near = set().union(*(around(c) for c in every)) if every else set()
    print(
        f"{len(rows)} dated landslides read, {len(cases)} cases in the EGMS window, "
        f"{len(every)} places kept away from controls",
        file=sys.stderr,
    )

    out: list[dict[str, Any]] = []
    tiles = sorted(args.tiles.glob("EGMS_L3_*_U_*.csv"))
    for path in tiles:
        x0, y0, x1, y1 = _tile_box(path)
        here = [(c, d) for c, d in cases if x0 <= c.minx < x1 and y0 <= c.miny < y1]
        if not here:
            continue
        frame = read_csv(path)
        series = Series(frame)
        occupied = {cell_at(x, y) for x, y in zip(frame["easting"], frame["northing"], strict=True)}
        candidates = sorted(occupied, key=lambda c: c.id)
        controls = matched_controls(
            here, candidates, excluded=near, per_case=args.controls_per_case, seed=args.seed
        )
        for window in args.window_days:
            for kind, pairs in (("case", here), ("control", controls)):
                for cell, day in pairs:
                    m = series.before(
                        Cell(cell.id, cell.minx, cell.miny, cell.maxx, cell.maxy),
                        day,
                        window_days=window,
                        min_points=args.min_points,
                        min_acquisitions=args.min_acquisitions,
                        z=args.z,
                    )
                    out.append({"window_days": window, **_row(kind, path.stem, m)})
        print(f"{path.name}: {len(here)} cases, {len(controls)} controls", file=sys.stderr)

    if args.out:
        with args.out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["kind"])
            writer.writeheader()
            writer.writerows(out)

    reasons: dict[tuple[int, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for window in args.window_days:
        measured = [r for r in out if r["window_days"] == window]
        for r in measured:
            reasons[(window, r["kind"])][r["reasons"] or "measured"] += 1
        case_rows = [_as_motion(r) for r in measured if r["kind"] == "case"]
        control_rows = [_as_motion(r) for r in measured if r["kind"] == "control"]
        print(f"\nwindow {window} days")
        for kind in ("case", "control"):
            print(f"  {kind}s: {dict(reasons[(window, kind)])}")
        for s in compare_scores(case_rows, control_rows, SCORES):
            auc = "n/a" if s.auc is None else f"{s.auc:.3f}"
            print(f"  AUC {auc}  {s.score}  ({s.cases} cases, {s.controls} controls)")
    return 0


def _points(data: Any) -> list[tuple[float, float]]:
    """The points of a JSON list ({lon, lat} or [lon, lat]) or of a GeoJSON FeatureCollection."""
    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        return [
            (float(f["geometry"]["coordinates"][0]), float(f["geometry"]["coordinates"][1]))
            for f in data.get("features") or []
            if (f.get("geometry") or {}).get("type") == "Point"
        ]
    out: list[tuple[float, float]] = []
    for item in data:
        if isinstance(item, dict):
            if item.get("lon") is not None and item.get("lat") is not None:
                out.append((float(item["lon"]), float(item["lat"])))
        else:
            out.append((float(item[0]), float(item[1])))
    return out


def _as_motion(r: dict[str, Any]) -> MotionBefore:
    keep = {k: r[k] for k in MotionBefore.__dataclass_fields__ if k in r and k != "reasons"}
    return MotionBefore(**keep, reasons=tuple(x for x in r["reasons"].split("|") if x))


if __name__ == "__main__":
    raise SystemExit(main())

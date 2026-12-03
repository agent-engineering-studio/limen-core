"""Does a frequency-ratio susceptibility model beat S on held-out blocks? (#28)

The network lives here, and only here: the model, the folds and the
intervals are :mod:`limen_core.susceptibility`, the terrain
:mod:`limen_core.terrain` (pure, tested on synthetic DEMs).

For one box of the TINITALY tile ``--tile`` (UTM 32N metres, ``--box``;
the default is the Bologna Apennine and its foothills, 50 x 30 km):

1. **Sample.** A lattice point every ``--step`` metres. Label: the point is
   inside an IFFI landslide polygon (``frane_poly`` of ``--area``, IdroGEO
   open data, EPSG:32632).
2. **Predictors**, none of them read from IFFI:
   * slope (Horn) and TWI (D8 on the Priority-Flood+ε filled DEM) from
     TINITALY 1.1, 10 m, INGV, CC BY 4.0 (Tarquini et al. 2023,
     doi:10.13127/tinitaly/1.1), downloaded without a key;
   * the class of ISPRA's 1:100,000 lithology, from IdroGEO's open WMS
     (``GetMap`` without antialiasing, each pixel read back by the fill
     colour of the legend's rule; an edge pixel that matches no colour is
     unknown). "Materiale rimobilitato (frane)" is landslide material: it
     is read as unknown, or the model would learn IFFI back;
   * imperviousness and tree cover, Copernicus HRL 2018, from the EEA
     ImageServer through ``imageserver-export``. When the server does not
     answer they are unknown at every point, the run goes on without them
     and says so (the model's name stays: "every predictor read").
3. **Models**, on the same folds (``spatial_cv``, blocks of ``--block-m``,
   ``--buffer`` blocks dropped around each held-out block):
   * the frequency-ratio model (``frequency_ratio_fit``) on the predictors
     binned at fixed, a-priori edges (``EDGES``), with and without TWI;
   * **S as the engine computes it** (``MultiFactorScoringEngine``, the
     calibration in ``--calibration``) from ``StaticFactors`` with the slope
     of the DEM and ``iffi_density_500`` = IFFI PIFF points within 500 m;
     ``pai_class_norm`` (its 0-1 scale is Limen's loader's) and
     ``litho_weight`` (the 1:500,000 MASE map) are not read here: unknown,
     so 0, as the engine does without them;
   * S with ``iffi_density_500`` unknown: what S is where nobody mapped.
4. **The measure.** The pooled held-out AUC with a 95 % interval from
   resampling held-out blocks (``block_bootstrap``), and the interval of the
   difference between the model and each baseline on the same draws. By
   IFFI reliability stratum (``backtest.iffi_stratum``) of the municipality
   of each PIFF point in the box.

    uv run --group measure python benchmarks/susceptibility.py \\
        --data $DATA_ROOT/susceptibility --out susceptibility.json
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import sys
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from limen_core import calibration
from limen_core.backtest import iffi_stratum
from limen_core.static_layers import LITHOLOGY_LAYER
from limen_core.susceptibility import (
    BlockInterval,
    SpatialCV,
    bins,
    block_bootstrap,
    fixed,
    frequency_ratio,
    frequency_ratio_fit,
    spatial_cv,
)

TINITALY_URL = "https://tinitaly.pi.ingv.it/data_1.1/{tile}_s10/{tile}_s10.zip"
IDROGEO = "https://idrogeo.isprambiente.it"
WMS = f"{IDROGEO}/geoserver/wms"
LANDSLIDE_MATERIAL = "Materiale rimobilitato (frane)"
HRL = {
    "imperviousness": "HRL_ImperviousnessDensity_2018",
    "tree_cover": "HRL_TreeCoverDensity_2018",
}

#: The bins of the continuous predictors, fixed before any fit: 5° of slope,
#: one unit of TWI, and shares of imperviousness and tree cover. Not tuned.
EDGES: Mapping[str, Sequence[float]] = {
    "slope": (5, 10, 15, 20, 25, 30, 35, 40),
    "twi": (4, 5, 6, 7, 8, 9, 10, 12),
    "imperviousness": (0.01, 0.1, 0.3, 0.6),
    "tree_cover": (0.1, 0.3, 0.5, 0.7, 0.9),
}


@dataclass(frozen=True, slots=True)
class Row:
    x: float
    y: float
    slide: bool
    slope: float | None
    twi: float | None
    lithology: str | None
    imperviousness: float | None
    tree_cover: float | None
    iffi_500: int
    s: float
    s_without_iffi: float


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--box",
        type=float,
        nargs=4,
        default=(650_000, 4_900_000, 700_000, 4_930_000),
        metavar=("W", "S", "E", "N"),
        help="EPSG:32632 metres, inside --tile",
    )
    p.add_argument("--tile", default="w49065", help="TINITALY 1.1 tile (50 km, UTM 32N)")
    p.add_argument("--area", default="emilia-romagna", help="IdroGEO open-data area")
    p.add_argument("--data", type=Path, default=_default_data())
    p.add_argument("--calibration", type=Path, default=Path("tests/calibration"))
    p.add_argument("--margin", type=float, default=2_000.0, help="DEM read around the box (m)")
    p.add_argument("--step", type=float, default=250.0, help="sample lattice (m)")
    p.add_argument("--res", type=float, default=20.0, help="lithology and HRL grid (m)")
    p.add_argument("--block-m", type=float, default=5_000.0)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--buffer", type=int, default=1)
    p.add_argument("--prior", type=float, default=1.0)
    p.add_argument("--resamples", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--out", type=Path, help="write the results as JSON here")
    return p.parse_args(argv)


def _default_data() -> Path:
    root = os.environ.get("DATA_ROOT")
    return Path(root) / "susceptibility" if root else Path("data/susceptibility")


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- downloads


def _download(url: str, dest: Path) -> Path:
    import httpx

    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    _log(f"downloading {url}")
    with (
        httpx.stream("GET", url, follow_redirects=True, timeout=600) as r,
        part.open("wb") as f,
    ):
        r.raise_for_status()
        for chunk in r.iter_bytes(1 << 20):
            f.write(chunk)
    part.rename(dest)
    return dest


def _geojson(path: Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as z:
        out: list[dict[str, Any]] = []
        for name in z.namelist():
            if name.endswith((".json", ".geojson")):
                out += json.loads(z.read(name)).get("features") or []
    return out


# --------------------------------------------------------------------------- layers


@dataclass(frozen=True, slots=True)
class Raster:
    """A north-up grid: ``values[row][col]``, top-left at ``(left, top)``."""

    values: Any
    left: float
    top: float
    res: float

    def at(self, x: float, y: float) -> Any:
        col = math.floor((x - self.left) / self.res)
        row = math.floor((self.top - y) / self.res)
        h, w = self.values.shape[:2]
        if 0 <= row < h and 0 <= col < w:
            return self.values[row, col]
        return None


def _dem(zip_path: Path, tile: str, bounds: Sequence[float]) -> Raster:
    import numpy as np
    import rasterio
    from rasterio.windows import from_bounds

    inner = f"/vsizip/{zip_path}/{tile}_s10/{tile}_s10.tif"
    with rasterio.open(inner) as src:
        b = src.bounds
        w, s, e, n = (
            max(bounds[0], b.left + 50),
            max(bounds[1], b.bottom + 50),
            min(bounds[2], b.right - 50),
            min(bounds[3], b.top - 50),
        )
        window = from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths()
        z = src.read(1, window=window).astype("float64")
        transform = src.window_transform(window)
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
    return Raster(z, transform.c, transform.f, transform.a)


def _legend(layer: str) -> dict[tuple[int, int, int], str]:
    import httpx

    r = httpx.get(
        WMS,
        params={
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetLegendGraphic",
            "format": "application/json",
            "layer": layer,
        },
        timeout=120,
    )
    r.raise_for_status()
    out: dict[tuple[int, int, int], str] = {}
    for rule in r.json()["Legend"][0]["rules"]:
        for sym in rule.get("symbolizers") or []:
            fill = (sym.get("Polygon") or {}).get("fill")
            if fill:
                h = fill.lstrip("#")
                out[(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))] = rule["title"]
    return out


def _wms_classes(layer: str, box: Sequence[float], res: float) -> tuple[Raster, list[str]]:
    """A WMS layer as a grid of class titles: index into the list, -1 unknown."""
    import warnings

    import httpx
    import numpy as np
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    legend = _legend(layer)
    titles = sorted(set(legend.values()))
    code = {rgb: titles.index(t) for rgb, t in legend.items()}
    width = round((box[2] - box[0]) / res)
    height = round((box[3] - box[1]) / res)
    grid = np.full((height, width), -1, dtype=np.int16)
    chunk = 1000
    with httpx.Client(timeout=600) as client:
        for r0 in range(0, height, chunk):
            for c0 in range(0, width, chunk):
                h, w = min(chunk, height - r0), min(chunk, width - c0)
                left, top = box[0] + c0 * res, box[3] - r0 * res
                bbox = (left, top - h * res, left + w * res, top)
                resp = client.get(
                    WMS,
                    params={
                        "service": "WMS",
                        "version": "1.3.0",
                        "request": "GetMap",
                        "layers": layer,
                        "styles": "",
                        "crs": "EPSG:32632",
                        "bbox": ",".join(f"{v:.1f}" for v in bbox),
                        "width": str(w),
                        "height": str(h),
                        "format": "image/png",
                        "transparent": "true",
                        "format_options": "antialiasing:off",
                    },
                )
                resp.raise_for_status()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", NotGeoreferencedWarning)
                    with MemoryFile(resp.content) as mem, mem.open() as png:
                        img = np.moveaxis(png.read(), 0, -1)
                if img.shape[2] != 4:
                    raise SystemExit(f"{layer}: expected an RGBA PNG, got {img.shape}")
                rgb = img[..., 0].astype(np.int32) << 16 | img[..., 1].astype(np.int32) << 8
                rgb |= img[..., 2].astype(np.int32)
                part = np.full((h, w), -1, dtype=np.int16)
                for (cr, cg, cb), k in code.items():
                    part[(rgb == (cr << 16 | cg << 8 | cb)) & (img[..., 3] == 255)] = k
                grid[r0 : r0 + h, c0 : c0 + w] = part
    return Raster(grid, box[0], box[3], res), titles


async def _hrl(name: str, box: Sequence[float], res: float, dest: Path) -> Raster:
    import numpy as np
    import rasterio
    from imageserver_export import Grid, ImageServer, eea

    if not dest.exists():
        grid = Grid(
            crs=32632,
            left=box[0],
            top=box[3],
            res=res,
            width=round((box[2] - box[0]) / res),
            height=round((box[3] - box[1]) / res),
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        async with ImageServer(eea(name), retries=3, backoff_s=5.0) as server:
            # Small tiles, two at a time: the EEA server answers 503 to a 2048 px one.
            await server.export(
                grid, dest, valid_range=(0, 100), tile_px=512, concurrency=2, resume=True
            )
    with rasterio.open(dest) as src:
        v = src.read(1).astype("float64")
    v[(v < 0) | (v > 100)] = np.nan
    return Raster(v / 100.0, box[0], box[3], res)


def _rasterize(features: list[dict[str, Any]], dem: Raster) -> Raster:
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    shapes = [(f["geometry"], 1) for f in features if f.get("geometry")]
    h, w = dem.values.shape
    out = rasterize(
        shapes,
        out_shape=(h, w),
        transform=from_origin(dem.left, dem.top, dem.res, dem.res),
        fill=0,
        dtype="uint8",
    )
    return Raster(out, dem.left, dem.top, dem.res)


def _within(points: list[tuple[float, float]], radius: float) -> Callable[[float, float], int]:
    cells: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for x, y in points:
        cells.setdefault((math.floor(x / radius), math.floor(y / radius)), []).append((x, y))
    r2 = radius * radius

    def count(x: float, y: float) -> int:
        cx, cy = math.floor(x / radius), math.floor(y / radius)
        return sum(
            1
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for px, py in cells.get((cx + i, cy + j), ())
            if (px - x) ** 2 + (py - y) ** 2 <= r2
        )

    return count


# --------------------------------------------------------------------------- the measure


def _binned(name: str) -> Callable[[Row], str | None]:
    """The class of a row's ``name`` in the bins of :data:`EDGES`."""
    of = bins(EDGES[name])

    def classify(r: Row) -> str | None:
        value: float | None = getattr(r, name)
        return of(value)

    return classify


def _interval(i: BlockInterval) -> str:
    if i.auc is None or i.low is None or i.high is None:
        return "n/a"
    return f"{i.auc:.3f} [{i.low:.3f}, {i.high:.3f}]"


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    started = time.monotonic()
    import numpy as np

    from limen_core.models.risk import (
        CellFeatureBundle,
        ComponentBreakdown,
        DynamicInputs,
        RainfallSeries,
        StaticFactors,
    )
    from limen_core.scoring.engine import MultiFactorScoringEngine
    from limen_core.terrain import slope_deg, twi

    box = args.box
    data: Path = args.data
    tile_zip = _download(
        TINITALY_URL.format(tile=args.tile), data / "tinitaly" / f"{args.tile}_s10.zip"
    )
    poly_zip = _download(
        f"{IDROGEO}/opendata/frane/frane_poly_{args.area}_opendata.json.zip",
        data / "idrogeo" / f"frane_poly_{args.area}_opendata.json.zip",
    )
    piff_zip = _download(
        f"{IDROGEO}/opendata/frane/frane_piff_{args.area}_opendata.json.zip",
        data / "idrogeo" / f"frane_piff_{args.area}_opendata.json.zip",
    )

    m = args.margin
    dem = _dem(tile_zip.resolve(), args.tile, (box[0] - m, box[1] - m, box[2] + m, box[3] + m))
    _log(f"DEM {dem.values.shape} at {dem.res} m ({time.monotonic() - started:.0f} s)")
    cache = data / "derived" / f"{args.tile}_{'_'.join(f'{v:g}' for v in box)}_{m:g}.npz"
    if cache.exists():
        saved = np.load(cache)
        slope_grid, twi_grid = saved["slope"], saved["twi"]
    else:
        slope_grid, twi_grid = slope_deg(dem.values, dem.res), twi(dem.values, dem.res)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, slope=slope_grid, twi=twi_grid)
    slope = Raster(slope_grid, dem.left, dem.top, dem.res)
    wet = Raster(twi_grid, dem.left, dem.top, dem.res)
    _log(f"slope and TWI done ({time.monotonic() - started:.0f} s)")

    litho, litho_titles = _wms_classes(LITHOLOGY_LAYER, box, args.res)
    _log(f"lithology read ({time.monotonic() - started:.0f} s)")
    import httpx

    hrl: dict[str, Raster | None] = {}
    for k, name in HRL.items():
        try:
            hrl[k] = asyncio.run(
                _hrl(name, box, args.res, data / "hrl" / f"{name}_{args.tile}.tif")
            )
        except httpx.HTTPError as e:
            # Not measured is unknown: the layer is left out, and the output says so.
            _log(f"{name} not read ({e}): {k} is unknown at every point")
            hrl[k] = None
    _log(f"HRL read ({time.monotonic() - started:.0f} s)")

    def layer(k: str, x: float, y: float) -> Any:
        r = hrl[k]
        return None if r is None else r.at(x, y)

    def in_box(f: dict[str, Any]) -> bool:
        bb = f.get("bbox")
        return (
            bool(bb) and bb[2] >= box[0] and bb[0] <= box[2] and bb[3] >= box[1] and bb[1] <= box[3]
        )

    polys = [f for f in _geojson(poly_zip) if in_box(f)]
    slides = _rasterize(polys, dem)
    piff = [f for f in _geojson(piff_zip) if f.get("geometry")]
    pts = [tuple(f["geometry"]["coordinates"][:2]) for f in piff]
    near = _within([(float(x), float(y)) for x, y in pts], 500.0)
    municipalities = Counter(
        (f.get("properties") or {}).get("comune")
        for f in piff
        if box[0] <= f["geometry"]["coordinates"][0] <= box[2]
        and box[1] <= f["geometry"]["coordinates"][1] <= box[3]
    )
    _log(f"{len(polys)} IFFI polygons, {sum(municipalities.values())} PIFF points in the box")

    calibration.use(args.calibration)
    engine = MultiFactorScoringEngine()
    dynamic = DynamicInputs(
        valuation_time=dt.datetime(2026, 1, 1, tzinfo=dt.UTC), rainfall=RainfallSeries()
    )

    def s_of(static: StaticFactors) -> float:
        b = engine.score(
            CellFeatureBundle(aoi_id="box", cell_id="c", static=static, dynamic=dynamic)
        ).breakdown
        assert isinstance(b, ComponentBreakdown)
        return b.s

    def num(v: Any) -> float | None:
        return None if v is None or not math.isfinite(float(v)) else float(v)

    rows: list[Row] = []
    step = args.step
    ys = np.arange(box[1] + step / 2, box[3], step)
    xs = np.arange(box[0] + step / 2, box[2], step)
    for y in ys.tolist():
        for x in xs.tolist():
            if not math.isfinite(dem.at(x, y)):
                continue
            k = int(litho.at(x, y))
            lith = litho_titles[k] if k >= 0 else None
            if lith == LANDSLIDE_MATERIAL:
                lith = None
            sl = num(slope.at(x, y))
            iffi = near(x, y)
            base = StaticFactors(cell_id="c", slope_deg=sl)
            rows.append(
                Row(
                    x,
                    y,
                    bool(slides.at(x, y)),
                    sl,
                    num(wet.at(x, y)),
                    lith,
                    num(layer("imperviousness", x, y)),
                    num(layer("tree_cover", x, y)),
                    iffi,
                    s_of(base.model_copy(update={"iffi_density_500": float(iffi)})),
                    s_of(base),
                )
            )
    cases = sum(r.slide for r in rows)
    _log(f"{len(rows)} points, {cases} in a landslide ({time.monotonic() - started:.0f} s)")

    factors: dict[str, Callable[[Row], str | None]] = {
        "slope": _binned("slope"),
        "twi": _binned("twi"),
        "lithology": lambda r: r.lithology,
        "imperviousness": _binned("imperviousness"),
        "tree_cover": _binned("tree_cover"),
    }
    no_twi = {k: v for k, v in factors.items() if k != "twi"}

    def label(r: Row) -> bool:
        return r.slide

    fits: dict[str, Callable[[Sequence[Row]], Callable[[Row], float | None]]] = {
        "FR model (every predictor read)": frequency_ratio_fit(
            label=label, factors=factors, prior=args.prior
        ),
        "FR model without TWI": frequency_ratio_fit(label=label, factors=no_twi, prior=args.prior),
        "FR model, slope only": frequency_ratio_fit(
            label=label, factors={"slope": factors["slope"]}, prior=args.prior
        ),
        "S (engine: slope + iffi_density_500)": fixed(lambda r: r.s),
        "S without iffi_density (slope only)": fixed(lambda r: r.s_without_iffi),
        "iffi_density_500 alone": fixed(lambda r: float(r.iffi_500)),
    }
    cvs: dict[str, SpatialCV] = {}
    for name, fit in fits.items():
        cvs[name] = spatial_cv(
            rows,
            position=lambda r: (r.x, r.y),
            label=label,
            fit=fit,
            block_m=args.block_m,
            folds=args.folds,
            buffer_blocks=args.buffer,
            seed=args.seed,
        )
    _log(f"cross-validated ({time.monotonic() - started:.0f} s)")

    boot = {"resamples": args.resamples, "seed": args.seed}
    model = next(iter(cvs))
    results: dict[str, Any] = {}
    for name, cv in cvs.items():
        results[name] = {
            "pooled": asdict(block_bootstrap(cv, **boot)),
            "folds": [asdict(f) for f in cv.folds],
        }
    differences = {
        f"{model} - {base}": asdict(block_bootstrap(cvs[model], versus=cvs[base], **boot))
        for base in list(cvs)[1:]
    }
    from limen_core.iffi import iffi_reliability

    strata: Counter[str] = Counter()
    for code, n in municipalities.items():
        strata[iffi_stratum(iffi_reliability("comuni", f"{int(code):06d}"))] += n
    full = frequency_ratio(rows, label=label, factors=factors, prior=args.prior)

    known = {k: sum(1 for r in rows if getattr(r, k) is not None) for k in factors}
    print(f"\n{len(rows)} points every {step:g} m, {cases} in an IFFI landslide polygon")
    print(f"points where each predictor is known: {known}")
    print(
        f"blocks {args.block_m:g} m, {args.folds} folds, buffer {args.buffer} block(s); "
        f"95% interval over held-out blocks ({args.resamples} resamples)\n"
    )
    for name, r in results.items():
        i = BlockInterval(**r["pooled"])
        print(f"{_interval(i):<26} {name}  ({i.cases} cases, {i.controls} controls)")
    print()
    for name, d in differences.items():
        print(f"{_interval(BlockInterval(**d)):<26} {name}")
    print(f"\nIFFI stratum of the box's PIFF points by municipality: {dict(strata)}")
    print("\nFrequency ratios fitted on every point (read, not used for the AUCs):")
    for f, table in full.ratios.items():
        print(f"  {f}: " + ", ".join(f"{c} {v:.2f}" for c, v in table.items()))
    _log(f"done in {time.monotonic() - started:.0f} s")
    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "args": {k: str(v) for k, v in vars(args).items()},
                    "points": len(rows),
                    "cases": cases,
                    "known": known,
                    "results": results,
                    "differences": differences,
                    "iffi_strata": dict(strata),
                    "ratios": {k: dict(v) for k, v in full.ratios.items()},
                    "edges": {k: list(v) for k, v in EDGES.items()},
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

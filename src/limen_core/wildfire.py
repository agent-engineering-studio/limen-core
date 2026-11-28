"""The fire seen by satellite inside its burnt perimeter: how hard it burnt.

The wildfire join. ``effis-client`` gives the burnt perimeters, with the day
the fire started and the area EFFIS states; ``firms-client`` gives the fires
the satellites saw, each with its fire radiative power (FRP, in MW). Neither
knows the other. Here a perimeter takes the detections that fell inside it
around its day, and their power over its area is how hard it burnt: the
severity :mod:`limen_core.post_fire` turns into a factor.

The rule is Limen's (``fire_events_repo``, the SQL it replaces): a detection
counts when it is a vegetation fire (type 0), carries a power, falls within
``window_days`` days of the fire's date, and lies inside the perimeter or on
its edge.

Three things are kept, on purpose:

* **Not measured stays not measured.** A perimeter with no detection that
  counts has no power and no density: ``None``, never 0 (a burn the satellite
  missed is not a weak burn). A perimeter with no date, or no area, has no
  density either.
* **One layer at a time.** EFFIS serves two lists of burnt areas that do not
  count the same fires (``nrt.ba.poly`` lists heat that is not burnt
  vegetation, lava included; ``ms:modis.ba.poly`` misses only small fires).
  A perimeter carries the name of its layer, and :func:`seen_inside_all`
  refuses to mix two.
* **No geometry library.** The perimeter is a GeoJSON ``Polygon`` or
  ``MultiPolygon`` in longitude and latitude, holes included; a point is
  inside by the even-odd rule, and on an edge counts as inside.

Pure functions, no I/O.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Final, Protocol

#: The detection type of a vegetation fire, in FIRMS.
VEGETATION_FIRE: Final = 0

Ring = Sequence[Sequence[float]]


@dataclass(frozen=True, slots=True)
class Detection:
    """One fire the satellite saw: where, which day (UTC), its power and its type."""

    lon: float
    lat: float
    day: date
    frp_mw: float | None
    detection_type: int | None


class _HotspotLike(Protocol):
    @property
    def longitude(self) -> float: ...
    @property
    def latitude(self) -> float: ...
    @property
    def acq_date(self) -> date: ...
    @property
    def frp_mw(self) -> float | None: ...
    @property
    def detection_type(self) -> int | None: ...


def detection_of(hotspot: _HotspotLike) -> Detection:
    """A :class:`Detection` from anything shaped like ``firms_client.Hotspot``."""
    return Detection(
        hotspot.longitude,
        hotspot.latitude,
        hotspot.acq_date,
        hotspot.frp_mw,
        hotspot.detection_type,
    )


@dataclass(frozen=True, slots=True)
class Perimeter:
    """One burnt perimeter: its GeoJSON geometry, its day, its area and its layer."""

    id: str
    geometry: Mapping[str, Any]
    fire_date: date | None
    area_ha: float | None
    #: The EFFIS layer it comes from: two layers are never mixed.
    layer: str


class _AttributesLike(Protocol):
    @property
    def id(self) -> str | None: ...
    @property
    def fire_date(self) -> date | None: ...
    @property
    def area_ha(self) -> float | None: ...


def perimeter_of(
    feature: Mapping[str, Any], attributes: _AttributesLike, *, layer: str
) -> Perimeter | None:
    """A :class:`Perimeter` from an EFFIS GeoJSON feature and what it says about itself.

    ``attributes`` is anything shaped like ``effis_client.PerimeterAttributes``
    (``effis_client.perimeter_attributes(feature)``). ``None`` when the feature
    has no id or no (Multi)Polygon geometry.
    """
    geometry = feature.get("geometry") or {}
    if attributes.id is None or geometry.get("type") not in ("Polygon", "MultiPolygon"):
        return None
    return Perimeter(attributes.id, geometry, attributes.fire_date, attributes.area_ha, layer)


@dataclass(frozen=True, slots=True)
class FireSeen:
    """What the satellite saw inside one perimeter around its day."""

    perimeter: str
    layer: str
    #: The detections that count.
    detections: int
    #: Their total power in MW; ``None`` when none counts.
    frp_total_mw: float | None
    #: The power over the area, MW per hectare; ``None`` when either is missing.
    frp_density_mw_per_ha: float | None
    #: The days read: the fire's date and ``window_days`` either side.
    first_day: date
    last_day: date


def _on_segment(x: float, y: float, a: Sequence[float], b: Sequence[float]) -> bool:
    (ax, ay), (bx, by) = (a[0], a[1]), (b[0], b[1])
    if (bx - ax) * (y - ay) - (by - ay) * (x - ax) != 0:
        return False
    return min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by)


def _ring_state(x: float, y: float, ring: Ring) -> int:
    """1 inside, 0 outside, -1 on the ring itself."""
    inside = False
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        if _on_segment(x, y, a, b):
            return -1
        ay, by = a[1], b[1]
        if (ay > y) != (by > y):
            cross = a[0] + (y - ay) * (b[0] - a[0]) / (by - ay)
            if x < cross:
                inside = not inside
    return 1 if inside else 0


def _polygons(geometry: Mapping[str, Any]) -> list[list[Ring]]:
    kind = geometry.get("type")
    if kind == "Polygon":
        return [geometry["coordinates"]]
    if kind == "MultiPolygon":
        return list(geometry["coordinates"])
    raise ValueError(f"a perimeter is a Polygon or a MultiPolygon, not {kind!r}")


def contains(geometry: Mapping[str, Any], lon: float, lat: float) -> bool:
    """Whether ``(lon, lat)`` is inside a GeoJSON (Multi)Polygon or on its edge."""
    for rings in _polygons(geometry):
        if not rings:
            continue
        outer = _ring_state(lon, lat, rings[0])
        if outer == -1:
            return True
        if outer == 0:
            continue
        state = 1
        for hole in rings[1:]:
            h = _ring_state(lon, lat, hole)
            if h == -1:
                return True  # the edge of a hole is an edge of the perimeter
            if h == 1:
                state = 0
                break
        if state:
            return True
    return False


def _bbox(geometry: Mapping[str, Any]) -> tuple[float, float, float, float]:
    xs = [p[0] for rings in _polygons(geometry) for ring in rings[:1] for p in ring]
    ys = [p[1] for rings in _polygons(geometry) for ring in rings[:1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


def _counts(d: Detection) -> bool:
    return d.detection_type == VEGETATION_FIRE and d.frp_mw is not None


def _seen(
    perimeter: Perimeter, candidates: Iterable[Detection], first: date, last: date
) -> FireSeen:
    west, south, east, north = _bbox(perimeter.geometry)
    powers = [
        d.frp_mw
        for d in candidates
        if d.frp_mw is not None
        and first <= d.day <= last
        and west <= d.lon <= east
        and south <= d.lat <= north
        and contains(perimeter.geometry, d.lon, d.lat)
    ]
    total = sum(powers) if powers else None
    area = perimeter.area_ha
    density = None if total is None or not area or area <= 0 else total / area
    return FireSeen(perimeter.id, perimeter.layer, len(powers), total, density, first, last)


def seen_inside(
    perimeter: Perimeter, detections: Iterable[Detection], *, window_days: int
) -> FireSeen | None:
    """What the satellite saw inside one perimeter; ``None`` when it has no date."""
    if window_days < 0:
        raise ValueError(f"window_days must be >= 0, got {window_days}")
    if perimeter.fire_date is None:
        return None
    span = timedelta(days=window_days)
    first, last = perimeter.fire_date - span, perimeter.fire_date + span
    return _seen(perimeter, (d for d in detections if _counts(d)), first, last)


def seen_inside_all(
    perimeters: Iterable[Perimeter], detections: Iterable[Detection], *, window_days: int
) -> list[FireSeen]:
    """:func:`seen_inside` for many perimeters, in their order; the undated are left out.

    The detections are indexed by day once, so the cost grows with the
    perimeters and the detections of their days, not with their product.
    Raises ``ValueError`` when the perimeters come from more than one layer.
    """
    if window_days < 0:
        raise ValueError(f"window_days must be >= 0, got {window_days}")
    every = list(perimeters)
    layers = {p.layer for p in every}
    if len(layers) > 1:
        raise ValueError(f"perimeters from more than one EFFIS layer: {sorted(layers)}")
    by_day: dict[date, list[Detection]] = defaultdict(list)
    for d in detections:
        if _counts(d):
            by_day[d.day].append(d)
    span = timedelta(days=window_days)
    out: list[FireSeen] = []
    for p in every:
        if p.fire_date is None:
            continue
        first, last = p.fire_date - span, p.fire_date + span
        days = (first + timedelta(days=k) for k in range(2 * window_days + 1))
        out.append(_seen(p, (d for day in days for d in by_day.get(day, ())), first, last))
    return out


__all__ = [
    "VEGETATION_FIRE",
    "Detection",
    "FireSeen",
    "Perimeter",
    "contains",
    "detection_of",
    "perimeter_of",
    "seen_inside",
    "seen_inside_all",
]

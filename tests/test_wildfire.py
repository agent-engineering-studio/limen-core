from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pytest
from shapely.geometry import Point, shape

from limen_core.post_fire import PostFireParams, frp_severity
from limen_core.wildfire import (
    Detection,
    FireSeen,
    Perimeter,
    contains,
    detection_of,
    perimeter_of,
    seen_inside,
    seen_inside_all,
)

DAY = date(2026, 9, 13)  # a fire near Matera
SQUARE = [[16.0, 40.0], [16.1, 40.0], [16.1, 40.1], [16.0, 40.1], [16.0, 40.0]]
HOLE = [[16.04, 40.04], [16.06, 40.04], [16.06, 40.06], [16.04, 40.06], [16.04, 40.04]]
WITH_HOLE = {"type": "Polygon", "coordinates": [SQUARE, HOLE]}
TWO = {
    "type": "MultiPolygon",
    "coordinates": [[SQUARE], [[[16.2, 40.2], [16.3, 40.2], [16.25, 40.3], [16.2, 40.2]]]],
}


def fire(**kw: Any) -> Perimeter:
    fields: dict[str, Any] = {
        "id": "740998",
        "geometry": WITH_HOLE,
        "fire_date": DAY,
        "area_ha": 100.0,
        "layer": "ms:modis.ba.poly",
    }
    return Perimeter(**{**fields, **kw})


def seen(
    lon: float, lat: float, day: date = DAY, frp: float | None = 10.0, kind: int | None = 0
) -> Detection:
    return Detection(lon, lat, day, frp, kind)


def test_inside_outside_hole_and_edge() -> None:
    assert contains(WITH_HOLE, 16.01, 40.01)
    assert not contains(WITH_HOLE, 16.05, 40.05)  # in the hole
    assert not contains(WITH_HOLE, 16.2, 40.05)
    assert contains(WITH_HOLE, 16.0, 40.05)  # on the outer edge
    assert contains(WITH_HOLE, 16.04, 40.05)  # on the edge of the hole
    assert contains(TWO, 16.25, 40.25) and not contains(TWO, 16.15, 40.15)
    with pytest.raises(ValueError, match="a Polygon or a MultiPolygon"):
        contains({"type": "Point", "coordinates": [16.0, 40.0]}, 16.0, 40.0)


def test_the_same_answer_as_shapely() -> None:
    rng = random.Random(3)
    for geometry in (WITH_HOLE, TWO):
        poly = shape(geometry)
        for _ in range(3000):
            x, y = rng.uniform(15.95, 16.35), rng.uniform(39.95, 40.35)
            assert contains(geometry, x, y) == poly.intersects(Point(x, y)), (x, y)


def test_what_counts_inside_a_perimeter() -> None:
    detections = [
        seen(16.01, 40.01, frp=30.0),
        seen(16.02, 40.02, DAY + timedelta(days=5), frp=20.0),  # the last day of the window
        seen(16.02, 40.02, DAY + timedelta(days=6)),  # one day too late
        seen(16.05, 40.05),  # in the hole
        seen(16.5, 40.5),  # outside
        seen(16.01, 40.01, frp=None),  # no power
        seen(16.01, 40.01, kind=2),  # not a vegetation fire
        seen(16.01, 40.01, kind=None),  # type not said
    ]
    found = seen_inside(fire(), detections, window_days=5)
    assert found == FireSeen(
        "740998", "ms:modis.ba.poly", 2, 50.0, 0.5, DAY - timedelta(days=5), DAY + timedelta(days=5)
    )


def test_not_measured_stays_not_measured() -> None:
    none = seen_inside(fire(), [seen(16.5, 40.5)], window_days=5)
    assert none is not None and none.detections == 0
    assert none.frp_total_mw is None and none.frp_density_mw_per_ha is None
    no_area = seen_inside(fire(area_ha=None), [seen(16.01, 40.01)], window_days=5)
    zero_area = seen_inside(fire(area_ha=0.0), [seen(16.01, 40.01)], window_days=5)
    assert no_area and zero_area and no_area.frp_total_mw == 10.0
    assert no_area.frp_density_mw_per_ha is None and zero_area.frp_density_mw_per_ha is None
    assert seen_inside(fire(fire_date=None), [seen(16.01, 40.01)], window_days=5) is None
    with pytest.raises(ValueError, match="window_days must be >= 0"):
        seen_inside(fire(), [], window_days=-1)


def test_the_index_by_day_gives_the_same_answer() -> None:
    rng = random.Random(11)
    perimeters = [
        fire(
            id=str(k),
            fire_date=DAY + timedelta(days=rng.randint(-20, 20)),
            geometry=rng.choice([WITH_HOLE, TWO]),
        )
        for k in range(30)
    ] + [fire(id="undated", fire_date=None)]
    detections = [
        seen(
            rng.uniform(15.95, 16.35),
            rng.uniform(39.95, 40.35),
            DAY + timedelta(days=rng.randint(-30, 30)),
            rng.choice([None, rng.uniform(1, 80)]),
            rng.choice([0, 0, 0, 1, None]),
        )
        for _ in range(2000)
    ]
    all_at_once = seen_inside_all(perimeters, detections, window_days=5)
    one_by_one = [s for p in perimeters if (s := seen_inside(p, detections, window_days=5))]
    assert all_at_once == one_by_one and len(all_at_once) == 30


def test_two_layers_are_never_mixed() -> None:
    with pytest.raises(ValueError, match="more than one EFFIS layer"):
        seen_inside_all([fire(), fire(layer="nrt.ba.poly")], [], window_days=5)
    with pytest.raises(ValueError, match="window_days must be >= 0"):
        seen_inside_all([fire()], [], window_days=-1)


def test_a_firms_hotspot_becomes_a_detection() -> None:
    @dataclass
    class Hotspot:
        latitude: float
        longitude: float
        acq_date: date
        frp_mw: float | None
        detection_type: int | None

    assert detection_of(Hotspot(40.01, 16.01, DAY, 12.5, 0)) == Detection(
        16.01, 40.01, DAY, 12.5, 0
    )


def test_from_the_burn_to_its_severity() -> None:
    params = PostFireParams(
        peak_months=6,
        curve_denominator=72,
        window_months_max=24,
        severity_floor=0.4,
        frp_floor_mw_per_ha=0.2,
        frp_saturation_mw_per_ha=2.2,
    )
    found = seen_inside(fire(), [seen(16.01, 40.01, frp=120.0)], window_days=5)
    assert found is not None
    assert frp_severity(found.frp_density_mw_per_ha, params=params) == pytest.approx(0.5)
    missed = seen_inside(fire(), [], window_days=5)
    assert missed is not None and frp_severity(missed.frp_density_mw_per_ha, params=params) is None


def test_an_effis_feature_becomes_a_perimeter() -> None:
    @dataclass
    class Attributes:
        id: str | None
        fire_date: date | None
        area_ha: float | None

    feature = {"type": "Feature", "geometry": WITH_HOLE, "properties": {}}
    found = perimeter_of(feature, Attributes("740998", DAY, 67.0), layer="ms:modis.ba.poly")
    assert found == Perimeter("740998", WITH_HOLE, DAY, 67.0, "ms:modis.ba.poly")
    assert perimeter_of(feature, Attributes(None, DAY, 67.0), layer="x") is None
    point = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [16, 40]}}
    assert perimeter_of(point, Attributes("1", DAY, 1.0), layer="x") is None
    assert perimeter_of({"type": "Feature"}, Attributes("1", DAY, 1.0), layer="x") is None

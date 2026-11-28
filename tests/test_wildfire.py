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


# --- latest_fire: when each cell last burnt, and how hard ---------------------

from limen_core.wildfire import DAYS_PER_MONTH, latest_fire  # noqa: E402
from tests import limen_reference as ref  # noqa: E402

TODAY = date(2026, 11, 28)
RAMP = PostFireParams(
    peak_months=6.0,
    curve_denominator=18.0,
    window_months_max=24.0,
    severity_floor=0.5,
    frp_floor_mw_per_ha=0.06,
    frp_saturation_mw_per_ha=1.61,
)


def severity(density: float) -> float | None:
    return frp_severity(density, params=RAMP)


def decide(
    perimeters: dict[str, list[tuple[date, float | None]]],
    days: dict[str, list[date]],
    per_day: dict[date, int],
    *,
    min_hotspots: int = 3,
    as_of: date = TODAY,
) -> dict[str, tuple[float, float | None]]:
    return latest_fire(
        perimeters,
        days,
        per_day,
        min_hotspots=min_hotspots,
        as_of=as_of,
        window_months_max=RAMP.window_months_max,
        severity=severity,
    )


def test_the_newest_perimeter_of_a_cell_and_its_severity() -> None:
    old, new = TODAY - timedelta(days=300), TODAY - timedelta(days=60)
    out = decide({"c": [(old, 5.0), (new, 0.835)]}, {}, {})
    assert out == {"c": (2.0, severity(0.835))}
    assert severity(0.835) == pytest.approx(0.5)


def test_a_newer_confirmed_fire_wins_and_has_no_severity() -> None:
    burnt, seen = TODAY - timedelta(days=90), TODAY - timedelta(days=30)
    out = decide({"c": [(burnt, 1.0)]}, {"c": [seen]}, {seen: 3})
    assert out == {"c": (1.0, None)}


def test_a_day_with_too_few_detections_in_the_region_is_not_a_fire() -> None:
    burnt, glint = TODAY - timedelta(days=90), TODAY - timedelta(days=30)
    assert decide({"c": [(burnt, 1.0)]}, {"c": [glint]}, {glint: 2}) == {"c": (3.0, severity(1.0))}
    assert decide({}, {"d": [glint]}, {glint: 2}) == {}


def test_a_detection_on_the_perimeters_day_keeps_the_severity() -> None:
    day = TODAY - timedelta(days=30)
    assert decide({"c": [(day, 2.0)]}, {"c": [day]}, {day: 9}) == {"c": (1.0, 1.0)}


def test_an_unmeasured_density_has_no_severity() -> None:
    day = TODAY - timedelta(days=30)
    assert decide({"c": [(day, None)]}, {}, {}) == {"c": (1.0, None)}


def test_too_old_and_future_fires_are_left_out() -> None:
    too_old = TODAY - timedelta(days=int(24 * DAYS_PER_MONTH) + 1)
    edge = TODAY - timedelta(days=int(24 * DAYS_PER_MONTH))
    future = TODAY + timedelta(days=3)
    assert decide({"a": [(too_old, 1.0)], "b": [(edge, 1.0)]}, {}, {}) == {
        "b": (24.0, severity(1.0))
    }
    assert decide({"c": [(future, 1.0)]}, {"c": [future]}, {future: 9}) == {}


def test_two_perimeters_of_the_same_day_read_the_denser() -> None:
    day = TODAY - timedelta(days=30)
    for order in ([(day, 0.2), (day, 1.0), (day, None)], [(day, None), (day, 1.0), (day, 0.2)]):
        assert decide({"c": order}, {}, {}) == {"c": (1.0, severity(1.0))}


def test_it_agrees_with_limens_fire_check_on_random_cells() -> None:
    """The frozen copy of the query and the loop, against the function.

    No two perimeters of one cell share a day here: there the SQL takes
    either one and the function the denser, by design.
    """
    rng = random.Random(46)
    block = type("PostFireBlock", (), {"window_months_max": RAMP.window_months_max})()
    oldest = TODAY - timedelta(days=24 * 30.44)

    def reference_severity(density: float, *, post_fire: object) -> float | None:
        return severity(density)

    for _ in range(300):
        cells = [f"c{i}" for i in range(rng.randint(1, 12))]
        days = [TODAY - timedelta(days=rng.randint(-5, 900)) for _ in range(25)]
        perimeters: list[tuple[str, date, float | None]] = []
        for cell in cells:
            for day in rng.sample(days, rng.randint(0, 3)):
                density = None if rng.random() < 0.2 else rng.uniform(0.0, 3.0)
                perimeters.append((cell, day, density))
        detections = [(rng.choice(cells), rng.choice(days)) for _ in range(rng.randint(0, 30))]
        per_day = {d: rng.randint(0, 6) for d in days}
        min_hotspots = rng.randint(1, 5)

        rows = ref.fire_check_rows(
            perimeters, detections, per_day, min_hotspots=min_hotspots, oldest=oldest, oggi=TODAY
        )
        expected = ref.fire_check_loop(
            rows, oggi=TODAY, post_fire=block, frp_severity=reference_severity
        )
        by_cell: dict[str, list[tuple[date, float | None]]] = {}
        for cell, day, density in perimeters:
            by_cell.setdefault(cell, []).append((day, density))
        days_by_cell: dict[str, list[date]] = {}
        for cell, day in detections:
            days_by_cell.setdefault(cell, []).append(day)
        got = decide(by_cell, days_by_cell, per_day, min_hotspots=min_hotspots)
        assert got == expected

from __future__ import annotations

import random
from datetime import date

import pytest

from limen_core.cases import cell_at
from limen_core.motion_benchmark import (
    SLOW_MOVEMENTS,
    Kind,
    PointTrend,
    Row,
    benchmark,
    bootstrap_auc,
    cells_in_polygon,
    feature,
    is_slow,
    reliability_stratum,
    trend_features,
)
from limen_core.verification import auc

DAY = date(2024, 6, 1)


def test_which_landslides_are_slow() -> None:
    assert is_slow(4) is True  # colamento lento
    assert is_slow(8) is True  # DGPV
    assert is_slow(1) is False  # crollo
    assert is_slow(7) is False  # complesso: mixed, left out
    assert is_slow(None) is None and is_slow(0) is None
    # the velocity class, when known, decides
    assert is_slow(1, velocity=1) is True
    assert is_slow(4, velocity=5) is False
    assert is_slow(4, velocity=0) is True  # n.d.: back to the type
    assert set(SLOW_MOVEMENTS) == {2, 3, 4, 8}


def test_reliability_stratum() -> None:
    assert reliability_stratum(0.8) == "reliable"
    assert reliability_stratum(0.5) == "reliable"
    assert reliability_stratum(0.2) == "unreliable"
    assert reliability_stratum(None) == "not_measured"
    assert reliability_stratum(float("nan")) == "not_measured"
    assert reliability_stratum(0.6, reliable_from=0.7) == "unreliable"


def test_cells_in_a_polygon() -> None:
    square = [(0.0, 0.0), (3000.0, 0.0), (3000.0, 2000.0), (0.0, 2000.0)]
    assert len(cells_in_polygon([square])) == 6
    hole = [(1000.0, 0.0), (2000.0, 0.0), (2000.0, 1000.0), (1000.0, 1000.0)]
    assert "1000m_E1000_N0" not in cells_in_polygon([square, hole])
    assert len(cells_in_polygon([square, hole])) == 5
    tiny = [(4_400_100.0, 2_000_100.0), (4_400_300.0, 2_000_100.0), (4_400_200.0, 2_000_300.0)]
    assert cells_in_polygon([tiny]) == {cell_at(4_400_100.0, 2_000_100.0).id}
    assert cells_in_polygon([]) == set()


def test_trend_features() -> None:
    points = [
        PointTrend(date(2023, 1, 1), -12.0, 30.0),
        PointTrend(date(2023, 3, 1), 4.0, 15.0),
        PointTrend(date(2022, 1, 1), 1.0, 2.0),
        PointTrend(None, None, None),  # no fit: left out
    ]
    out = trend_features(points, as_of=DAY)
    assert out["share_broken"] == pytest.approx(2 / 3)
    assert out["abs_change_broken"] == 8.0
    assert out["max_delta_bic"] == 30.0
    calm = trend_features([PointTrend(date(2023, 1, 1), 1.0, 1.0)], as_of=DAY)
    assert calm == {"share_broken": 0.0, "abs_change_broken": None, "max_delta_bic": 1.0}
    assert trend_features([], as_of=DAY)["share_broken"] is None
    with pytest.raises(ValueError, match="a leak"):
        trend_features([PointTrend(DAY, 1.0, 50.0)], as_of=DAY)


def test_bootstrap_interval() -> None:
    rnd = random.Random(1)
    cases = [rnd.gauss(1.0, 1.0) for _ in range(80)]
    controls = [rnd.gauss(0.0, 1.0) for _ in range(200)]
    i = bootstrap_auc([*cases, None], controls, resamples=300, seed=3)
    assert i.auc == pytest.approx(auc(cases, controls))
    assert i.low is not None and i.high is not None and i.auc is not None
    assert i.low < i.auc < i.high
    assert i.cases == 80 and i.controls == 200
    assert i.beats_chance is True
    assert bootstrap_auc([*cases, None], controls, resamples=300, seed=3) == i
    coin = bootstrap_auc(controls[:100], controls[100:], resamples=300, seed=3)
    assert coin.beats_chance is False
    assert coin.low is not None and coin.low < 0.5 < (coin.high or 0)
    empty = bootstrap_auc([], controls)
    assert empty.auc is None and empty.beats_chance is None
    with pytest.raises(ValueError, match="resamples"):
        bootstrap_auc(cases, controls, resamples=0)
    with pytest.raises(ValueError, match="level"):
        bootstrap_auc(cases, controls, level=1.0)


def _rows() -> list[Row]:
    rnd = random.Random(7)
    out: list[Row] = []
    for i in range(240):
        kind: Kind = "case" if i % 8 in (0, 1) else "control"
        region = "Toscana" if i % 2 else "Calabria"
        reliable = "reliable" if i % 3 else "unreliable"
        # The feature tells cases apart in Toscana only; unmeasured now and then.
        shift = 1.5 if kind == "case" and region == "Toscana" else 0.0
        v: float | None = rnd.gauss(shift, 1.0)
        if i % 10 == 9:
            v = None
        out.append(
            Row(
                cell_at(i * 1000.0 + 1, 1.0),
                DAY,
                kind,
                {"region": region, "reliability": reliable},
                {"velocity_before": None if v is None else -v},
            )
        )
    return out


def test_benchmark_by_stratum() -> None:
    rows = _rows()
    results = benchmark(
        rows,
        {"sinking": feature("velocity_before", lambda v: -v)},
        resamples=200,
        seed=1,
    )
    by = {(r.stratum, r.value): r for r in results}
    assert set(by) == {
        ("all", "all"),
        ("region", "Calabria"),
        ("region", "Toscana"),
        ("reliability", "reliable"),
        ("reliability", "unreliable"),
    }
    assert by[("region", "Toscana")].interval.beats_chance is True
    assert by[("region", "Calabria")].interval.beats_chance is False
    total = by[("all", "all")]
    assert total.unmeasured == (
        sum(1 for r in rows if r.kind == "case" and r.features["velocity_before"] is None),
        sum(1 for r in rows if r.kind == "control" and r.features["velocity_before"] is None),
    )
    assert total.interval.cases + total.unmeasured[0] == sum(r.kind == "case" for r in rows)
    # a stratum too thin is left out
    thin = benchmark(rows, {"v": feature("velocity_before")}, resamples=10, min_rows=1000)
    assert thin == []


def test_feature_reads_none_and_nan_as_unmeasured() -> None:
    row = Row(cell_at(1.0, 1.0), DAY, "case", features={"a": float("nan"), "b": -2.0})
    assert feature("a")(row) is None
    assert feature("missing")(row) is None
    assert feature("b", abs)(row) == 2.0

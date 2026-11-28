from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from limen_core.agreement import bands, compare, pair, pearson
from tests import limen_reference as limen


def test_pairs_only_where_both_measured() -> None:
    ours: dict[tuple[str, int], dict[str, float | None]] = {
        ("a", 1): {"fwi": 10.0, "ffmc": 80.0},
        ("a", 2): {"fwi": 12.0, "ffmc": None},
        ("b", 1): {"fwi": 5.0},
    }
    reference = {
        ("a", 1): {"fwi": 8.0, "ffmc": 82.0},
        ("a", 2): {"fwi": 15.0, "ffmc": 85.0},
        ("c", 1): {"fwi": 1.0},
    }
    assert pair(ours, reference) == {"fwi": [(10.0, 8.0), (12.0, 15.0)], "ffmc": [(80.0, 82.0)]}
    assert pair({}, reference) == {}


def test_the_agreement_of_one_component() -> None:
    (found,) = compare({"dc": [(10.0, 8.0), (12.0, 15.0), (20.0, 20.0)]})
    assert (found.component, found.n) == ("dc", 3)
    assert found.bias == pytest.approx(-1 / 3)  # ours is lower on average
    assert found.mae == pytest.approx(5 / 3)
    assert found.rmse == pytest.approx((13 / 3) ** 0.5)
    assert found.r is not None and 0.9 < found.r < 1.0
    assert found.same_class is None and found.above is None
    assert compare({"dc": []}) == []


def test_the_correlation_needs_three_pairs_that_vary() -> None:
    assert pearson([1.0, 2.0], [1.0, 2.0]) is None
    assert pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)


def test_the_classes_are_the_callers() -> None:
    classify = bands([11.2, 21.3, 38.0])  # three edges: four bands
    assert [classify(v) for v in (0.0, 11.2, 30.0, 50.0)] == [0, 1, 2, 3]
    (fwi, dc) = compare(
        {"fwi": [(5.0, 6.0), (25.0, 12.0), (12.0, 40.0), (39.0, 38.0)], "dc": [(1.0, 2.0)]},
        classify=classify,
    )
    assert fwi.same_class == 0.5 and fwi.above == 0.25
    assert dc.same_class is None  # only the components named are classified
    (named,) = compare({"dc": [(1.0, 30.0)]}, classify=classify, classified=["dc"])
    assert named.same_class == 0.0 and named.above == 0.0
    with pytest.raises(ValueError, match="lower_bounds must grow"):
        bands([10.0, 10.0])


def test_the_same_numbers_as_limen() -> None:
    rng = random.Random(20261128)
    lows = (0.15, 0.35, 0.55, 0.75)
    cutoffs = SimpleNamespace(
        low=SimpleNamespace(lo=lows[0]),
        moderate=SimpleNamespace(lo=lows[1]),
        high=SimpleNamespace(lo=lows[2]),
        very_high=SimpleNamespace(lo=lows[3]),
    )
    in_bands = bands(lows)
    for _ in range(200):
        normalisation_max = rng.uniform(20, 80)

        def classify(fwi: float, top: float = normalisation_max) -> int:
            return in_bands(min(max(fwi, 0.0) / top, 1.0))

        pairs = {
            name: [(rng.uniform(-2, 90), rng.uniform(-2, 90)) for _ in range(rng.randint(0, 12))]
            for name in ("fwi", "ffmc", "dmc")
        }
        ours = compare(pairs, classify=classify)
        theirs = limen.confronta(pairs, normalisation_max=normalisation_max, cutoffs=cutoffs)
        assert [
            (a.component, a.n, a.bias, a.mae, a.rmse, a.r, a.same_class, a.above) for a in ours
        ] == [
            (e.componente, e.n, e.bias, e.mae, e.rmse, e.r, e.stessa_classe, e.sopra)
            for e in theirs
        ]

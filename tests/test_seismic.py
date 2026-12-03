from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from limen_core.seismic import (
    SeismicParams,
    Shaking,
    ThresholdMemory,
    decayed_pga,
    rain_threshold_reduction,
    seismic,
    seismic_factor,
)
from tests import limen_reference as limen

NOW = datetime(2026, 11, 28, 12, tzinfo=UTC)
PARAMS = SeismicParams(
    tau_days=2.0,
    min_magnitude=4.0,
    lookback_days=7,
    pga_threshold_g=0.1,
    pga_scale_g=0.03,
    pga_min_g=0.02,
)
MEMORY = ThresholdMemory(max_reduction=0.3, memory_days=90.0, lookback_days=365)


def block(params: SeismicParams, memory: ThresholdMemory | None) -> Any:
    """Limen's SeismicBlock, with its own attribute names."""
    soglia = (
        None
        if memory is None
        else SimpleNamespace(
            riduzione_max=memory.max_reduction,
            memoria_giorni=memory.memory_days,
            lookback_giorni=memory.lookback_days,
        )
    )
    return SimpleNamespace(
        tau_days=params.tau_days,
        min_magnitude=params.min_magnitude,
        lookback_days=params.lookback_days,
        pga_threshold_g=params.pga_threshold_g,
        pga_scale_g=params.pga_scale_g,
        pga_min_g=params.pga_min_g,
        soglia_pioggia=soglia,
    )


def quake(days_ago: float, magnitude: float = 5.5, pga_g: float = 0.2) -> Shaking:
    return Shaking(NOW - timedelta(days=days_ago), magnitude, pga_g)


def test_the_shaking_fades_in_days() -> None:
    assert decayed_pga([quake(0)], as_of=NOW, params=PARAMS) == pytest.approx(0.2)
    assert decayed_pga([quake(2)], as_of=NOW, params=PARAMS) == pytest.approx(0.2 / 2.718281828)
    assert decayed_pga([], as_of=NOW, params=PARAMS) == 0.0


def test_the_largest_counts_not_the_sum() -> None:
    both = decayed_pga([quake(1, pga_g=0.1), quake(1, pga_g=0.3)], as_of=NOW, params=PARAMS)
    assert both == decayed_pga([quake(1, pga_g=0.3)], as_of=NOW, params=PARAMS)


def test_what_does_not_count() -> None:
    small, old, future = quake(1, magnitude=3.9), quake(7.5), quake(-0.5)
    assert decayed_pga([small, old, future], as_of=NOW, params=PARAMS) == 0.0
    assert (
        rain_threshold_reduction(
            [small, quake(400), future], as_of=NOW, params=PARAMS, memory=MEMORY
        )
        == 0.0
    )


def test_the_factor_starts_from_zero() -> None:
    assert seismic_factor(0.0199, params=PARAMS) == 0.0
    assert seismic_factor(0.02, params=PARAMS) == 0.0
    assert 0.0 < seismic_factor(0.021, params=PARAMS) < 0.01  # no step at the edge
    assert seismic_factor(0.1, params=PARAMS) == pytest.approx(0.465, abs=0.01)
    assert seismic_factor(1.0, params=PARAMS) == pytest.approx(1.0)
    pga, factor = seismic([quake(0)], as_of=NOW, params=PARAMS)
    assert pga == pytest.approx(0.2) and factor == seismic_factor(pga, params=PARAMS)


def test_the_rain_threshold_remembers_for_months() -> None:
    # A month later the shaking that counts is gone, the weakened slope is not.
    event = [quake(30)]
    assert decayed_pga(event, as_of=NOW, params=PARAMS) == 0.0
    lowered = rain_threshold_reduction(event, as_of=NOW, params=PARAMS, memory=MEMORY)
    assert lowered == pytest.approx(0.3 * seismic_factor(0.2, params=PARAMS) * 0.7165, rel=1e-3)
    assert 0.0 < lowered < MEMORY.max_reduction
    assert rain_threshold_reduction(event, as_of=NOW, params=PARAMS, memory=None) == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"tau_days": 0.0},
        {"lookback_days": -1},
        {"pga_scale_g": 0.0},
    ],
)
def test_parameters_that_make_no_sense(bad: dict[str, float]) -> None:
    fields = {
        "tau_days": 2.0,
        "min_magnitude": 4.0,
        "lookback_days": 7,
        "pga_threshold_g": 0.1,
        "pga_scale_g": 0.03,
        "pga_min_g": 0.02,
    }
    with pytest.raises(ValueError, match="must be > 0"):
        SeismicParams(**{**fields, **bad})  # type: ignore[arg-type]


def test_a_memory_that_makes_no_sense() -> None:
    with pytest.raises(ValueError, match=r"max_reduction must be in \(0, 1\)"):
        ThresholdMemory(max_reduction=1.0, memory_days=90, lookback_days=365)
    with pytest.raises(ValueError, match="memory_days must be > 0"):
        ThresholdMemory(max_reduction=0.3, memory_days=0, lookback_days=365)


def test_the_same_numbers_as_limen() -> None:
    rng = random.Random(20261128)
    for _ in range(300):
        params = SeismicParams(
            tau_days=rng.uniform(0.5, 10),
            min_magnitude=rng.uniform(3, 5),
            lookback_days=rng.randint(1, 30),
            pga_threshold_g=rng.uniform(0.03, 0.3),
            pga_scale_g=rng.uniform(0.005, 0.1),
            pga_min_g=rng.uniform(0.001, 0.05),
        )
        memory = (
            None
            if rng.random() < 0.2
            else ThresholdMemory(
                max_reduction=rng.uniform(0.05, 0.9),
                memory_days=rng.uniform(10, 200),
                lookback_days=rng.randint(30, 730),
            )
        )
        events = [
            Shaking(
                NOW - timedelta(days=rng.uniform(-2, 800)),
                rng.uniform(2.5, 7),
                rng.choice([0.0, rng.uniform(0, 0.6)]),
            )
            for _ in range(rng.randint(0, 6))
        ]
        theirs = block(params, memory)
        pga = decayed_pga(events, as_of=NOW, params=params)
        assert pga == limen.pga_local(events, as_of=NOW, seismic=theirs)
        assert seismic_factor(pga, params=params) == limen.seismic_factor(pga, seismic=theirs)
        assert rain_threshold_reduction(
            events, as_of=NOW, params=params, memory=memory
        ) == limen.riduzione_soglia_pioggia(events, as_of=NOW, seismic=theirs)

"""The moved modules that came without tests of their own.

Limen tests them through its commands and its database, which do not come
here. These check them directly, and against the functions of this package
that say the same thing in plain values.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from limen_core import calibration
from limen_core.agreement import bands, compare
from limen_core.models.hazard import HazardType
from limen_core.models.risk import RiskLevel, SeismicHistoryEvent
from limen_core.scoring import regional_thresholds
from limen_core.scoring.regional_thresholds import (
    SeismicBlock,
    SogliaPioggiaSismica,
    TettoPerNodoBlock,
    load_hazard_thresholds,
)
from limen_core.scoring.seismic_decay import compute_seismic, riduzione_soglia_pioggia
from limen_core.scoring.wildfire.climatology import LIVELLI, percentile, quantili, tetto_del_nodo
from limen_core.scoring.wildfire.confronto import classe_fwi, confronta
from limen_core.seismic import (
    SeismicParams,
    Shaking,
    ThresholdMemory,
    rain_threshold_reduction,
    seismic,
)

NOW = datetime(2026, 11, 28, 12, tzinfo=UTC)


def test_the_quantiles_of_a_month() -> None:
    q = quantili([float(v) for v in range(101)])
    assert len(q) == len(LIVELLI) == 21 and q[0] == 0 and q[10] == 50 and q[-1] == 100
    assert percentile(37.5, q) == pytest.approx(37.5)
    assert percentile(-1, q) == 0.0 and percentile(200, q) == 100.0
    with pytest.raises(ValueError, match="servono valori"):
        quantili([])
    with pytest.raises(ValueError, match="attesi 21 quantili"):
        percentile(1.0, [1.0, 2.0])


def test_a_flat_stretch_reads_as_its_middle() -> None:
    # Winter: most days at 0. A value of 0 is neither the lowest nor the highest of them.
    q = quantili([0.0] * 80 + [float(v) for v in range(1, 21)])
    assert percentile(0.0, q) == 37.5  # the quantiles at 0 run from the 0th to the 75th
    assert percentile(q[-1], q) == 100.0


def test_the_ceiling_of_a_node() -> None:
    block = TettoPerNodoBlock(quantile=95.0, mesi=(7, 8), minimo=20.0)
    july = quantili([float(v) for v in range(41)])  # 95th: 38
    august = quantili([float(v) for v in range(61)])  # 95th: 57
    assert tetto_del_nodo({7: july, 8: august}, block, 50.0) == pytest.approx(47.5)
    assert tetto_del_nodo({7: july}, block, 30.0) == 30.0  # never above the maximum
    assert tetto_del_nodo({1: july}, block, 50.0) is None  # no month asked for


def test_the_comparison_is_the_one_of_agreement() -> None:
    wildfire = load_hazard_thresholds(HazardType.WILDFIRE)
    cutoffs = wildfire.classes
    lows = [cutoffs.low.lo, cutoffs.moderate.lo, cutoffs.high.lo, cutoffs.very_high.lo]
    in_bands = bands(lows)
    rng = random.Random(7)
    pairs = {
        name: [(rng.uniform(0, 70), rng.uniform(0, 70)) for _ in range(40)]
        for name in ("fwi", "dc")
    }
    assert classe_fwi(0.0, normalisation_max=50.0, cutoffs=cutoffs) is RiskLevel.None_
    theirs = confronta(pairs, normalisation_max=50.0, cutoffs=cutoffs)
    ours = compare(pairs, classify=lambda fwi: in_bands(min(max(fwi, 0.0) / 50.0, 1.0)))
    assert [
        (e.componente, e.n, e.bias, e.mae, e.rmse, e.r, e.stessa_classe, e.sopra) for e in theirs
    ] == [(a.component, a.n, a.bias, a.mae, a.rmse, a.r, a.same_class, a.above) for a in ours]
    assert confronta({"fwi": []}, normalisation_max=50.0, cutoffs=cutoffs) == []


def test_the_seismic_block_is_the_one_of_seismic() -> None:
    block = SeismicBlock(
        tau_days=2.0,
        min_magnitude=4.0,
        lookback_days=7,
        pga_threshold_g=0.1,
        pga_scale_g=0.03,
        pga_min_g=0.02,
        soglia_pioggia=SogliaPioggiaSismica(
            riduzione_max=0.3, memoria_giorni=90.0, lookback_giorni=365
        ),
    )
    params = SeismicParams(2.0, 4.0, 7, 0.1, 0.03, 0.02)
    memory = ThresholdMemory(0.3, 90.0, 365)
    rng = random.Random(11)
    for _ in range(100):
        rows = [
            (NOW - timedelta(days=rng.uniform(-1, 400)), rng.uniform(3, 7), rng.uniform(0, 0.5))
            for _ in range(rng.randint(0, 5))
        ]
        limen = [
            SeismicHistoryEvent(
                event_id=str(k), origin_time=t, magnitude=m, distance_km=1.0, pga_g=p
            )
            for k, (t, m, p) in enumerate(rows)
        ]
        plain = [Shaking(t, m, p) for t, m, p in rows]
        assert compute_seismic(limen, as_of=NOW, seismic=block) == seismic(
            plain, as_of=NOW, params=params
        )
        assert riduzione_soglia_pioggia(
            limen, as_of=NOW, seismic=block
        ) == rain_threshold_reduction(plain, as_of=NOW, params=params, memory=memory)
    assert block.giorni_da_leggere == 365


def test_the_calibration_folder_must_be_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    named = calibration.directory()
    monkeypatch.setattr(calibration, "_directory", None)
    monkeypatch.delenv(calibration.ENV, raising=False)
    with pytest.raises(calibration.CalibrationMissingError, match="no calibration folder"):
        calibration.directory()
    monkeypatch.setenv(calibration.ENV, str(tmp_path))
    assert calibration.hazard_file("landslide.yaml") == tmp_path / "hazards" / "landslide.yaml"
    monkeypatch.undo()
    assert calibration.directory() == named


def test_the_default_path_is_asked_when_needed() -> None:
    import limen_core.scoring as scoring

    assert calibration.hazard_file("landslide.yaml") == scoring.DEFAULT_THRESHOLDS_PATH
    assert regional_thresholds.DEFAULT_THRESHOLDS_PATH.exists()
    with pytest.raises(AttributeError, match="no attribute 'NOPE'"):
        scoring.NOPE
    with pytest.raises(AttributeError, match="no attribute 'NOPE'"):
        regional_thresholds.NOPE

"""``limen_core.verification`` against Limen's own code.

Limen's functions are frozen in ``tests/limen_reference_verification.py``.
"""

from __future__ import annotations

import math
import random
from array import array
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from limen_core import verification as v
from tests import limen_reference_cutoffs as ref_cutoffs
from tests import limen_reference_verification as ref

SEEDS = range(300)


def _scores(rng: random.Random, n: int) -> list[float]:
    # Rounded so that ties are common, as they are in real scores.
    return [round(rng.random() * 3, 1) for _ in range(n)]


# --------------------------------------------------------------------------- separation


@pytest.mark.parametrize("seed", SEEDS)
def test_auc_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    cases = _scores(rng, rng.randint(0, 30))
    controls = _scores(rng, rng.randint(0, 60))
    if rng.random() < 0.3:
        cases.append(math.nan)
        controls.append(math.inf)
    ours = v.auc(cases, controls)
    theirs = ref.cosismico_auc(cases, controls)
    assert (ours is None) == (theirs is None)
    if ours is not None:
        assert ours == pytest.approx(theirs, abs=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_auc_of_and_stratified_are_limens(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(1, 120)
    scores = _scores(rng, n)
    labels = [rng.random() < 0.25 for _ in range(n)]
    strata = [f"{rng.randint(0, 4)}:{rng.randint(0, 2)}" for _ in range(n)]
    values, positive = np.array(scores), np.array(labels, dtype=bool)

    ours = v.auc_of(scores, labels)
    theirs = ref.misure_auc(values, positive)
    assert (ours is None) == (theirs is None)
    if ours is not None:
        assert ours == pytest.approx(theirs, abs=1e-12)

    s_ours, used = v.stratified_auc(scores, labels, strata)
    s_theirs, used_theirs = ref.auc_stratificata(values, positive, np.array(strata))
    assert used == used_theirs
    assert (s_ours is None) == (s_theirs is None)
    if s_ours is not None:
        assert s_ours == pytest.approx(s_theirs, abs=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
def test_paired_auc_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    groups = [
        (_scores(rng, rng.randint(0, 3)), _scores(rng, rng.randint(0, 6)))
        for _ in range(rng.randint(0, 20))
    ]
    assert v.paired_auc(groups) == ref.auc_appaiata(groups)


# --------------------------------------------------------------------------- contingency


@pytest.mark.parametrize("seed", SEEDS)
def test_contingency_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(0, 80)
    labels = [rng.random() < 0.3 for _ in range(n)]
    probs = [rng.random() for _ in range(n)]
    threshold = rng.choice([0.0, 0.3, 0.5, 0.9, 1.1])
    c = v.Contingency.at(labels, probs, threshold=threshold)

    hit, far = ref.hit_rate_far(labels, probs, threshold=threshold)
    skill, sens, spec = ref.tss(labels, probs, threshold=threshold)
    # Limen writes 0.0 where the denominator is empty; here it is None.
    assert (c.hit_rate or 0.0) == pytest.approx(hit)
    assert (c.false_alarm_ratio or 0.0) == pytest.approx(far)
    assert (c.specificity or 0.0) == pytest.approx(spec)
    assert (c.hit_rate or 0.0) == pytest.approx(sens)
    if c.tss is not None:
        assert c.tss == pytest.approx(skill)


@pytest.mark.parametrize("seed", SEEDS)
def test_threshold_for_recall_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    n = rng.randint(0, 60)
    labels = [rng.random() < 0.3 for _ in range(n)]
    probs = [rng.random() for _ in range(n)]
    for row in ref.threshold_sweep(labels, probs):
        ours = v.threshold_for_recall(labels, probs, row["recall_target"])
        if ours is None:
            assert row["threshold"] == 1.0
            assert not any(labels)
        else:
            assert ours == pytest.approx(row["threshold"], abs=1e-12)
            c = v.Contingency.at(labels, probs, threshold=ours)
            assert (c.hit_rate or 0.0) == pytest.approx(row["hit_rate"])
            assert (c.false_alarm_ratio or 0.0) == pytest.approx(row["far"])


def test_quantile_is_numpys() -> None:
    rng = random.Random(7)
    for _ in range(200):
        xs = [rng.random() for _ in range(rng.randint(1, 40))]
        q = rng.random()
        assert v.quantile(xs, q) == pytest.approx(float(np.quantile(xs, q)), abs=1e-12)


def test_quantile_is_limen_commons_and_keeps_its_contract() -> None:
    from limen_common.stats import quantile as common

    rng = random.Random(11)
    for _ in range(200):
        xs = [rng.uniform(-5.0, 5.0) for _ in range(rng.randint(1, 40))]
        q = rng.random()
        assert v.quantile(xs, q) == common(xs, q)
    with pytest.raises(ValueError):
        v.quantile([], 0.5)
    with pytest.raises(ValueError):
        v.quantile([float("nan")], 0.5)
    with pytest.raises(ValueError):
        v.quantile([1.0, float("inf")], 0.5)
    with pytest.raises(ValueError):
        v.quantile([1.0], 1.5)
    # NaN is not a value: it is left out.
    assert v.quantile([1.0, float("nan"), 3.0], 0.5) == 2.0


def test_csi_counts_hits_over_everything_but_quiet() -> None:
    c = v.Contingency(hits=2, false_alarms=1, misses=1, correct_negatives=96)
    assert c.csi == 0.5
    assert v.Contingency(0, 0, 0, 5).csi is None


# --------------------------------------------------------------------------- alert budget


def _budget_values(rng: random.Random, n: int) -> list[float]:
    # Steps and zeros, as an isotonic calibrator and quiet cells give them.
    steps = [0.0, 0.0, 0.1, 0.25, 0.25, 0.5, 0.9, rng.random()]
    return [rng.choice(steps) if rng.random() < 0.7 else rng.random() for _ in range(n)]


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


@pytest.mark.parametrize("seed", SEEDS)
def test_cutoff_for_share_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    values = _budget_values(rng, rng.randint(0, 80))
    share = rng.choice([0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, rng.random()])
    ours = v.cutoff_for_share(values, share)
    theirs = ref_cutoffs.soglia_a_carico(values, share)
    assert ours == theirs
    assert v.cutoff_for_share(iter(values), share) == theirs


@pytest.mark.parametrize("seed", SEEDS)
def test_cutoff_at_most_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    rows = [array("f", _budget_values(rng, rng.randint(0, 20))) for _ in range(rng.randint(0, 12))]
    share = rng.choice([0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, rng.random()])
    ours = v.cutoff_at_most(rows, share)
    assert _same(ours, ref_cutoffs.soglia_quota(rows, share))
    assert _same(v.cutoff_at_most(iter([list(r) for r in rows]), share), ours)
    n = sum(len(r) for r in rows)
    fired = sum(x >= ours for r in rows for x in r)
    assert fired <= round(share * n)


def test_cutoff_for_share_ties_may_exceed_and_zero_never_fires() -> None:
    assert v.cutoff_for_share([0.9, 0.3, 0.3, 0.3, 0.3, 0.1], 2 / 6) == (0.3, 5 / 6)
    assert v.cutoff_for_share([0.0, 0.0, 0.0, 0.5], 0.75) == (0.5, 0.25)
    assert v.cutoff_for_share([0.0, 0.0], 0.5) == (math.inf, 0.0)
    assert v.cutoff_for_share([], 0.1) == (math.inf, 0.0)


def test_cutoff_at_most_does_not_fire_zero() -> None:
    rows = [array("f", [0.0, 0.0, 0.0]), array("f", [0.0, 0.5, 0.0])]
    assert v.cutoff_at_most(rows, 0.5) == pytest.approx(0.5)


def test_cutoff_at_most_rises_over_a_tie() -> None:
    """Isotonic steps: asking 2 of 6 on a step of 4 does not fire 4 (Limen #483)."""
    rows = [array("f", [0.9, 0.3, 0.3, 0.3, 0.3, 0.1])]
    assert v.cutoff_at_most(rows, 2 / 6) == pytest.approx(0.9)
    assert v.cutoff_at_most([[0.5, 0.5, 0.5]], 1 / 3) == math.inf


def test_cutoff_at_most_of_share_zero_fires_nothing() -> None:
    assert v.cutoff_at_most([array("f", [0.9, 0.1])], 0.0) == math.inf
    assert v.cutoff_at_most([], 0.5) == math.inf


# --------------------------------------------------------------------------- calibration


@pytest.mark.parametrize("seed", SEEDS)
def test_brier_and_reliability_are_limens(seed: int) -> None:
    rng = random.Random(seed)
    pairs = [(rng.random(), rng.random() < 0.3) for _ in range(rng.randint(1, 100))]
    labels = [o for _, o in pairs]
    probs = [p for p, _ in pairs]
    # scikit-learn's brier_score_loss is the mean squared difference.
    expected = float(np.mean((np.array(probs) - np.array(labels, dtype=float)) ** 2))
    assert v.brier(labels, probs) == pytest.approx(expected)
    ours = [
        (b.lo, b.hi, b.predicted_mean, b.observed_freq, b.count) for b in v.reliability_bins(pairs)
    ]
    assert ours == ref.reliability_bins(pairs)


def test_brier_of_nothing_is_none() -> None:
    assert v.brier([], []) is None


@pytest.mark.parametrize("seed", SEEDS)
def test_mean_lead_hours_is_limens(seed: int) -> None:
    rng = random.Random(seed)
    t0 = datetime(2026, 10, 1, tzinfo=UTC)
    n = rng.randint(0, 20)
    issued = [t0 + timedelta(hours=rng.randint(0, 200)) for _ in range(n)]
    events = [t0 + timedelta(hours=rng.randint(0, 200)) for _ in range(n)]
    hits = [rng.random() < 0.6 for _ in range(n)]
    ours = v.mean_lead_hours(issued, events, hits=hits)
    theirs = ref.mean_lead_time_hours(issued, events, hits=hits)
    assert (ours or 0.0) == pytest.approx(theirs)


# --------------------------------------------------------------------------- event outcome

_LEVELS = [None, "None", "Low", "Moderate", "High", "VeryHigh"]
_VERDICT = {
    "not_verifiable": "non_verificabile",
    "ahead": "anticipata",
    "same_time": "contemporanea",
    "missed": "mancata",
}


def _iso(t: datetime | None) -> str | None:
    return None if t is None else t.isoformat()


def _random_record(rng: random.Random) -> tuple[dict[str, Any], v.EventRecord]:
    event = datetime(2026, 11, 1, 12, tzinfo=UTC) + timedelta(hours=rng.randint(0, 500))
    history = rng.choice([None, event - timedelta(days=rng.randint(-3, 40))])
    partitions = rng.choice(
        [None, (event - timedelta(days=rng.randint(0, 20))).replace(tzinfo=None)]
    )
    background = rng.choice(_LEVELS)
    runs = [
        v.Run(event - timedelta(hours=rng.randint(-5, 80)), rng.choice(_LEVELS[1:]))  # type: ignore[arg-type]
        for _ in range(rng.choice([0, 0, 1, 2, 4]))
    ]
    first = rng.choice([None, event - timedelta(hours=rng.randint(-5, 30))])
    record = v.EventRecord(
        event=event,
        history_from=history,
        background=background,
        forecast_max=rng.choice(_LEVELS),
        runs=runs,
        cells=rng.choice([0, 3, 12]),
        partitions_from=partitions,
        hazard_assessed=rng.choice([None, True, False]),
        background_assessed=rng.choice([None, True, False]),
        forecast_assessed=rng.choice([None, True, False]),
        now_max=rng.choice(_LEVELS),
        now_first_moderate=first,
        now_measured=rng.random() < 0.5,
        now_unmeasured=rng.random() < 0.3,
    )
    measure: dict[str, Any] = {
        "evento": event.isoformat(),
        "storico_dal": _iso(history),
        "partizioni_dal": _iso(partitions),
        "celle": record.cells,
        "fondo_classe_max": background,
        "classe_prevista_max": record.forecast_max,
        "corse": [{"run_at": r.issued.isoformat(), "classe": r.level} for r in runs],
        "adesso_classe_max": record.now_max,
        "adesso_primo_moderato": _iso(first),
        "adesso_misurato": record.now_measured,
        "adesso_non_misurato": record.now_unmeasured,
    }
    for key, value in (
        ("pericolo_valutato", record.hazard_assessed),
        ("fondo_valutato", record.background_assessed),
        ("previsione_valutata", record.forecast_assessed),
    ):
        if value is not None:
            measure[key] = value
    return measure, record


@pytest.mark.parametrize("seed", range(2000))
def test_event_outcome_is_limens(seed: int) -> None:
    measure, record = _random_record(random.Random(seed))
    verdict, reason = ref.esito(measure)
    out = v.event_outcome(record)
    assert _VERDICT[out.verdict] == verdict, reason
    if out.verdict == "ahead":
        assert out.lead_hours is not None
        assert f"{out.level} previsto {out.lead_hours:.0f} h prima" in reason
    lead = v.lead_above_background(record)
    assert lead == ref.anticipo_sopra_fondo(measure)


def test_a_moderate_background_is_not_a_warning() -> None:
    """Melito, 10 October 2026: 71 hours of Moderate were the ground, not a lead."""
    event = datetime(2026, 10, 10, 2, tzinfo=UTC)
    record = v.EventRecord(
        event=event,
        history_from=event - timedelta(days=30),
        background="Moderate",
        forecast_max="Moderate",
        runs=[v.Run(event - timedelta(hours=71), "Moderate")],
        cells=12,
    )
    out = v.event_outcome(record)
    assert out.verdict == "missed"
    assert v.lead_above_background(record) is None


# --------------------------------------------------------------------------- strict budget (#62)


def test_strict_cutoff_six_distinct_values_at_ten_percent_fires_nothing() -> None:
    """round(0.6) = 1 fires 1/6 = 16.7 % > 10 %; floor(0.6) = 0 fires nothing."""
    values = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    assert v.cutoff_at_most([values], 0.1) == 0.9  # the historical parity
    b = v.strict_cutoff([values], 0.1)
    assert (b.cutoff, b.n, b.budget, b.fired, b.excluded) == (math.inf, 6, 0, 0, 0)
    assert b.fired_share == 0.0


def test_strict_cutoff_ties_rise_and_never_exceed_the_budget() -> None:
    b = v.strict_cutoff([[0.9, 0.3, 0.3, 0.3, 0.3, 0.1]], 2 / 6)
    assert (b.cutoff, b.budget, b.fired) == (0.9, 2, 1)
    b = v.strict_cutoff([[0.5, 0.5, 0.5]], 2 / 3)
    assert (b.cutoff, b.budget, b.fired) == (math.inf, 2, 0)


def test_strict_cutoff_zero_never_fires_and_unmeasured_is_excluded() -> None:
    b = v.strict_cutoff([[0.0, 0.0, 0.0, 0.0], [None, math.nan, math.inf]], 0.5)
    assert (b.cutoff, b.n, b.budget, b.fired, b.excluded) == (math.inf, 4, 2, 0, 3)
    b = v.strict_cutoff([[0.7, 0.2, 0.0, 0.0]], 0.5)
    assert (b.cutoff, b.fired) == (0.2, 2)
    assert v.strict_cutoff([], 0.5).fired_share is None


def test_strict_cutoff_reads_the_share_as_written() -> None:
    """0.29 * 100 is 28.999999999999996 in binary: the budget is still 29."""
    values = [float(i + 1) for i in range(100)]
    b = v.strict_cutoff([values], 0.29)
    assert (b.budget, b.fired, b.cutoff) == (29, 29, 72.0)
    assert v.strict_cutoff([values], 0.1).budget == 10
    assert v.strict_cutoff([values], 1.0).fired == 100


@pytest.mark.parametrize("share", [-0.1, 1.5, math.nan, math.inf])
def test_strict_cutoff_rejects_a_share_outside_zero_one(share: float) -> None:
    with pytest.raises(ValueError, match="share"):
        v.strict_cutoff([[0.5]], share)


@pytest.mark.parametrize("seed", range(20))
def test_strict_cutoff_agrees_with_the_old_one_when_the_budget_is_whole(seed: int) -> None:
    rnd = random.Random(seed)
    n = rnd.randint(10, 200)
    values = [round(rnd.random(), 2) for _ in range(n)]
    k = rnd.randint(1, n)
    share = k / n
    b = v.strict_cutoff([values], share)
    assert b.fired <= b.budget <= k
    if b.budget == k:
        assert b.cutoff == v.cutoff_at_most([values], share)


# --------------------------------------------------------------------------- exact recall (#62)


def test_recall_cutoff_two_positives_at_ninety_percent_catches_both() -> None:
    labels, scores = [True, True], [0.2, 0.8]
    assert v.threshold_for_recall(labels, scores, 0.9) == pytest.approx(0.26)  # parity
    r = v.recall_cutoff(labels, scores, 0.9)
    assert r is not None
    assert (r.threshold, r.caught, r.positives, r.recall) == (0.2, 2, 2, 1.0)


def test_recall_cutoff_is_the_highest_threshold_that_reaches_the_target() -> None:
    labels = [True] * 5 + [False] * 3
    scores = [0.9, 0.7, 0.7, 0.4, 0.1, 0.95, 0.5, 0.0]
    r = v.recall_cutoff(labels, scores, 0.5)
    assert r is not None
    # ceil(2.5) = 3: the third highest event is 0.7, and its tie is caught too.
    assert (r.threshold, r.caught) == (0.7, 3)
    assert r.recall >= 0.5


def test_recall_cutoff_endpoints_ties_and_unmeasured() -> None:
    assert v.recall_cutoff([False, False], [0.1, 0.2], 0.5) is None
    assert v.recall_cutoff([True, True], [None, math.nan], 0.5) is None
    r = v.recall_cutoff([True, True, True], [0.3, 0.3, None], 1.0)
    assert r is not None and (r.threshold, r.caught, r.positives, r.excluded) == (0.3, 2, 2, 1)
    r = v.recall_cutoff([True], [0.3], 0.0)
    assert r is not None and (r.threshold, r.caught) == (math.inf, 0)
    with pytest.raises(ValueError, match="recall"):
        v.recall_cutoff([True], [0.3], 1.2)
    with pytest.raises(ValueError):
        v.recall_cutoff([True], [0.3, 0.4], 0.5)


# ---------------------------------------------------------------- unknown is not zero (#62)


def test_paired_auc_leaves_unmeasured_scores_out() -> None:
    assert v.paired_auc([([0.9, math.nan], [0.1, None])]) == (1.0, 1)
    assert v.paired_auc([([math.nan], [0.1])]) == (None, 0)


def test_stratified_auc_weights_the_pairs_it_really_holds() -> None:
    scores = [0.9, math.nan, 0.1, 0.2, 0.8, 0.3]
    labels = [True, True, False, True, False, False]
    strata = ["a", "a", "a", "b", "b", "b"]
    # a: 1 case x 1 control -> 1.0; b: 1 case x 2 controls -> 0.0
    value, used = v.stratified_auc(scores, labels, strata)
    assert value == pytest.approx(1 / 3) and used == 2


def test_contingency_does_not_count_an_unmeasured_case_as_quiet() -> None:
    t = v.Contingency.at([True, True, False, False], [0.9, math.nan, None, 0.1], threshold=0.5)
    assert (t.hits, t.misses, t.false_alarms, t.correct_negatives, t.excluded) == (1, 0, 0, 1, 2)
    assert t.hit_rate == 1.0


@pytest.mark.parametrize("p", [-0.01, 1.01, math.nan])
def test_brier_and_reliability_refuse_what_is_not_a_probability(p: float) -> None:
    with pytest.raises(ValueError, match="probability"):
        v.brier([True], [p])
    with pytest.raises(ValueError, match="probability"):
        v.reliability_bins([(p, True)])

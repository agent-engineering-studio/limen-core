from __future__ import annotations

from dataclasses import dataclass

import pytest

from limen_core.flood import FluvialEvidence, fluvial_evidence, hold_back, observed

#: glofas_ewds.KNOWN_FLOODS on its branch feat/standard (0.4.0).
KNOWN_FLOODS = {
    "large": {"long": (16, 18), "flash": (0, 1)},
    "medium": {"long": (4, 5), "flash": (0, 1)},
    "small": {"long": (5, 5), "flash": (4, 11)},
}


@dataclass(frozen=True)
class Credibility:
    years: int | None
    members: int
    members_over: int
    share: float
    runs_in_a_row: int | None


@dataclass(frozen=True)
class Trust:
    size: str
    level: str


@dataclass(frozen=True)
class PlaceWater:
    water_km2: float
    observed_share: float | None


def held(evidence: FluvialEvidence) -> tuple[str, ...]:
    return hold_back(evidence, min_share=0.4, min_runs=2, blind_sizes=("small",))


def test_the_evidence_of_a_node() -> None:
    found = fluvial_evidence(
        1.8, Credibility(5, 51, 31, 31 / 51, 3), Trust("large", "good"), record=KNOWN_FLOODS
    )
    assert found == FluvialEvidence(
        1.8, 5, 31, 51, 31 / 51, 3, "large", "good", {"long": (16, 18), "flash": (0, 1)}
    )
    quiet = fluvial_evidence(0.4, None, Trust("medium", "fair"))
    assert quiet.years is None and quiet.share is None and quiet.record == {}


def test_a_large_river_three_runs_in_a_row_speaks() -> None:
    evidence = fluvial_evidence(
        1.8, Credibility(5, 51, 31, 31 / 51, 3), Trust("large", "good"), record=KNOWN_FLOODS
    )
    assert held(evidence) == ()


def test_senigallia_a_small_river_cannot_see_a_flash_flood() -> None:
    # 15 September 2022: 0.4 m3/s on a cell whose 2-year flood is 33.4.
    evidence = fluvial_evidence(
        0.01, Credibility(None, 51, 0, 0.0, None), Trust("small", "poor"), record=KNOWN_FLOODS
    )
    assert held(evidence) == ("river_blind_to_flash", "few_members", "first_run")
    assert evidence.record["flash"] == (4, 11)


def test_no_river_and_unknowns_hold_back() -> None:
    nothing = fluvial_evidence(None, None, Trust("none", "none"))
    assert held(nothing) == ("no_river", "few_members", "first_run")
    first = fluvial_evidence(2.0, Credibility(20, 51, 40, 40 / 51, 1), Trust("medium", "fair"))
    assert held(first) == ("first_run",)


@pytest.mark.parametrize(
    ("min_share", "min_runs", "message"),
    [(1.5, 2, r"min_share must be in \[0, 1\]"), (0.4, 0, "min_runs must be at least 1")],
)
def test_limits_that_make_no_sense(min_share: float, min_runs: int, message: str) -> None:
    evidence = fluvial_evidence(None, None, Trust("none", "none"))
    with pytest.raises(ValueError, match=message):
        hold_back(evidence, min_share=min_share, min_runs=min_runs, blind_sizes=())


def test_faenza_seen_and_not_seen() -> None:
    # EMSR664: 12.26 km2 of water, the whole municipality observed.
    assert observed(PlaceWater(12.26, 1.0), min_observed_share=0.5, min_water_km2=0.1) == "flooded"
    # EMSR659: 0.40 km2 of water, but only 7 % of Faenza looked at.
    assert (
        observed(PlaceWater(0.40, 0.07), min_observed_share=0.5, min_water_km2=0.1)
        == "not_observed"
    )
    assert observed(PlaceWater(0.0, 0.9), min_observed_share=0.5, min_water_km2=0.1) == "dry"
    assert observed(None, min_observed_share=0.5, min_water_km2=0.1) == "not_observed"
    assert (
        observed(PlaceWater(1.0, None), min_observed_share=0.5, min_water_km2=0.1) == "not_observed"
    )
    with pytest.raises(ValueError, match="min_observed_share"):
        observed(None, min_observed_share=2.0, min_water_km2=0.1)
    with pytest.raises(ValueError, match="min_water_km2"):
        observed(None, min_observed_share=0.5, min_water_km2=-1.0)

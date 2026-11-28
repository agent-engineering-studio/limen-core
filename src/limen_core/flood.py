"""A forecast river peak with how far to trust it, and the water seen after.

The flood join. ``glofas-ewds`` forecasts the discharge of a river cell, says
how many members of the ensemble reach which level and for how many runs in a
row (its ``Credibility``), and how far its rivers can be trusted by size (its
``Trust``, from a record of 41 Italian floods). ``copernicus-ems`` maps the
water seen from satellite over a place (its ``PlaceWater``). None imports the
others; here they meet.

* :func:`fluvial_evidence`: the peak, its credibility and the trust of the
  river in one record, facts only.
* :func:`hold_back`: the reasons, if any, not to let the fluvial branch speak
  on its own: too few members, a first run, a river too small to see a
  flash flood. Every limit is the caller's; no reason is invented here.
* :func:`observed`: what the satellite says about a place after an event:
  ``"flooded"``, ``"dry"``, or ``"not_observed"`` when too little of the
  place was looked at. Seven per cent of Faenza observed is not a dry Faenza.

**What the record says, and why the hold-back exists.** On the GloFAS 4
reanalysis, 25 of 28 known floods from long, wide rain reached the 2-year
level of their river cell, and 4 of 13 flash floods did (Senigallia, 15
September 2022: 0.4 m³/s on a cell whose 2-year flood is 33.4). On a small
river the fluvial branch cannot see a flash flood: the rain and the rainfall
thresholds have to speak there. Pure functions, no I/O.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

#: A river of no size: no GloFAS river within reach of the place.
NO_RIVER = "none"

Observed = Literal["flooded", "dry", "not_observed"]


class _CredibilityLike(Protocol):
    @property
    def years(self) -> int | None: ...
    @property
    def members(self) -> int: ...
    @property
    def members_over(self) -> int: ...
    @property
    def share(self) -> float: ...
    @property
    def runs_in_a_row(self) -> int | None: ...


class _TrustLike(Protocol):
    @property
    def size(self) -> str: ...
    @property
    def level(self) -> str: ...


@dataclass(frozen=True, slots=True)
class FluvialEvidence:
    """A forecast peak at a place, with how far to trust it. ``None``: not known."""

    #: The forecast peak over the node's own ordinary high flow (``fluvial_trigger``'s input).
    ratio: float | None
    #: The return period of the official level the peak reaches, in years.
    years: int | None
    #: Members of the ensemble at that level, of how many.
    members_over: int | None
    members: int | None
    #: ``members_over / members``.
    share: float | None
    #: Runs in a row that forecast that level; ``None`` with no earlier run stored.
    runs_in_a_row: int | None
    #: The size of the river: ``large``, ``medium``, ``small`` or ``none``.
    river_size: str
    #: How far the rivers of that size can be trusted: ``good``, ``fair``, ``poor``, ``none``.
    river_trust: str
    #: Known floods the model saw, of how many, on rivers of that size: ``{kind: (seen, known)}``.
    record: Mapping[str, tuple[int, int]]


def fluvial_evidence(
    ratio: float | None,
    credibility: _CredibilityLike | None,
    trust: _TrustLike,
    *,
    record: Mapping[str, Mapping[str, tuple[int, int]]] | None = None,
) -> FluvialEvidence:
    """The record of one node: ``glofas_ewds.credibility(...)``, ``glofas_ewds.trust(...)``.

    ``record`` is ``glofas_ewds.KNOWN_FLOODS``: the entry of the river's size
    is kept. ``credibility`` is ``None`` when no peak reaches a level.
    """
    c = credibility
    return FluvialEvidence(
        ratio=ratio,
        years=None if c is None else c.years,
        members_over=None if c is None else c.members_over,
        members=None if c is None else c.members,
        share=None if c is None else c.share,
        runs_in_a_row=None if c is None else c.runs_in_a_row,
        river_size=trust.size,
        river_trust=trust.level,
        record=dict((record or {}).get(trust.size, {})),
    )


def hold_back(
    evidence: FluvialEvidence,
    *,
    min_share: float,
    min_runs: int,
    blind_sizes: Collection[str],
) -> tuple[str, ...]:
    """Why the fluvial branch should not speak on its own here; empty when nothing stands against.

    * ``no_river``: no river within reach;
    * ``river_blind_to_flash``: a river of a size in ``blind_sizes``, where a
      flash flood is shorter than the day the model averages;
    * ``few_members``: the share of members at the level is below
      ``min_share``, or not known;
    * ``first_run``: fewer than ``min_runs`` runs in a row, or not known.

    The limits have no default: they come from a backtest, and the caller has it.
    """
    if not 0.0 <= min_share <= 1.0:
        raise ValueError(f"min_share must be in [0, 1], got {min_share}")
    if min_runs < 1:
        raise ValueError(f"min_runs must be at least 1, got {min_runs}")
    reasons: list[str] = []
    if evidence.river_size == NO_RIVER:
        reasons.append("no_river")
    elif evidence.river_size in blind_sizes:
        reasons.append("river_blind_to_flash")
    if evidence.share is None or evidence.share < min_share:
        reasons.append("few_members")
    if evidence.runs_in_a_row is None or evidence.runs_in_a_row < min_runs:
        reasons.append("first_run")
    return tuple(reasons)


class _PlaceWaterLike(Protocol):
    @property
    def water_km2(self) -> float: ...
    @property
    def observed_share(self) -> float | None: ...


def observed(
    water: _PlaceWaterLike | None,
    *,
    min_observed_share: float,
    min_water_km2: float,
) -> Observed:
    """What the satellite says about a place after an event (``copernicus_ems.places.PlaceWater``).

    ``not_observed`` when no product looked there (``None``) or less than
    ``min_observed_share`` of the place was looked at; then ``flooded`` when
    at least ``min_water_km2`` of water was mapped, otherwise ``dry``. A place
    seen for a small share is not a dry place: the flood may be in the rest.
    """
    if not 0.0 <= min_observed_share <= 1.0:
        raise ValueError(f"min_observed_share must be in [0, 1], got {min_observed_share}")
    if min_water_km2 < 0:
        raise ValueError(f"min_water_km2 must be >= 0, got {min_water_km2}")
    if water is None or water.observed_share is None or water.observed_share < min_observed_share:
        return "not_observed"
    return "flooded" if water.water_km2 >= min_water_km2 else "dry"


__all__ = [
    "NO_RIVER",
    "FluvialEvidence",
    "Observed",
    "fluvial_evidence",
    "hold_back",
    "observed",
]

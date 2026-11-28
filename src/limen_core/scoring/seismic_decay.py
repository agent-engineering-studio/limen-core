"""Local PGA with exponential time decay (§2.4).

For every seismic event ``i`` in the lookback window with
``M ≥ min_magnitude``:

    pga_decayed_i = PGA_event_i · exp(−Δt_i / τ)

``pga_local`` is then the max over all events. The seismic E-component
is the sigmoid:

    E = sigmoid((pga_local − pga_threshold) / pga_scale)

falling to 0 when no event exceeds the lookback window or magnitude
threshold. Units of g (gravitational acceleration) throughout.

Local PGA estimation per event is *out of scope* for this prompt — it
comes from INGV ShakeMap when available (Phase 2) or, in a future
prompt, from a GMPE attenuation model. The bundle assembler hands the
engine the per-event PGA, the engine only does the decay + sigmoid.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from limen_core import seismic as _s
from limen_core.models.risk import SeismicHistoryEvent
from limen_core.scoring.regional_thresholds import SeismicBlock

# The computations are those of :mod:`limen_core.seismic`; this module keeps
# Limen's names and its configuration blocks.


def _params(block: SeismicBlock) -> _s.SeismicParams:
    return _s.SeismicParams(
        tau_days=block.tau_days,
        min_magnitude=block.min_magnitude,
        lookback_days=block.lookback_days,
        pga_threshold_g=block.pga_threshold_g,
        pga_scale_g=block.pga_scale_g,
        pga_min_g=block.pga_min_g,
    )


def _shakings(events: Iterable[SeismicHistoryEvent]) -> list[_s.Shaking]:
    return [_s.Shaking(ev.origin_time, ev.magnitude, ev.pga_g) for ev in events]


def pga_local(
    events: Iterable[SeismicHistoryEvent],
    *,
    as_of: datetime,
    seismic: SeismicBlock,
) -> float:
    """Return the decayed local PGA in g (0 if no qualifying event)."""
    return _s.decayed_pga(_shakings(events), as_of=as_of, params=_params(seismic))


def seismic_factor(
    pga: float,
    *,
    seismic: SeismicBlock,
) -> float:
    """A local PGA in g as a factor from 0 to 1, starting from 0 at ``pga_min_g`` (#284)."""
    return _s.seismic_factor(pga, params=_params(seismic))


def riduzione_soglia_pioggia(
    events: Iterable[SeismicHistoryEvent],
    *,
    as_of: datetime,
    seismic: SeismicBlock,
) -> float:
    """Di quanto scende la soglia di pioggia della cella, in ``[0, riduzione_max]`` (#441).

    0 senza blocco ``soglia_pioggia``.
    """
    soglia = seismic.soglia_pioggia
    memory = (
        None
        if soglia is None
        else _s.ThresholdMemory(
            max_reduction=soglia.riduzione_max,
            memory_days=soglia.memoria_giorni,
            lookback_days=soglia.lookback_giorni,
        )
    )
    return _s.rain_threshold_reduction(
        _shakings(events), as_of=as_of, params=_params(seismic), memory=memory
    )


def compute_seismic(
    events: Iterable[SeismicHistoryEvent],
    *,
    as_of: datetime,
    seismic: SeismicBlock,
) -> tuple[float, float]:
    """Convenience: returns ``(pga_local_g, seismic_factor)``."""
    return _s.seismic(_shakings(events), as_of=as_of, params=_params(seismic))

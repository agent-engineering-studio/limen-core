"""Post-fire amplification window (§2.4) e severità del bruciato (#67).

A burnt slope is hydrologically distinct for ~2 years after a fire:
infiltration drops, runoff and shallow-instability risk increases.
We model the amplification factor as a Gaussian bell centred at
``peak_months`` and zero outside ``[0, window_months_max]``:

    F(m) = exp(−((m − peak_months)² / curve_denominator))    if 0 ≤ m ≤ window_max
         = 0                                                 otherwise

**La severità modula l'ampiezza, non la forma.** Un incendio di chioma severo
e una bruciatura di stoppie non lasciano il versante nello stesso stato, ma il
decorso temporale dell'idrofobicità è lo stesso: cambia quanto, non quando.
Quindi la severità entra come fattore moltiplicativo sull'ampiezza e la
campana resta dov'era.

    F(m, sev) = F(m) · (severity_floor + (1 − severity_floor) · sev)

Il moltiplicatore è **≤ 1 per costruzione**: la severità può solo attenuare
un allarme, mai inventarne uno. Con ``severity=None`` — nessuna misura
disponibile — o ``severity_floor = 1`` il risultato è identico a prima, quindi
nessun ricalibro è obbligato.

La severità viene dalla densità di potenza radiativa FIRMS, non dal dNBR: il
dNBR sarebbe la misura giusta ma il suo endpoint Copernicus richiede una
richiesta manuale, e ``EffisClient.fetch_dnbr`` è rimasto uno stub. La firma
accetta un numero in [0,1] e non si accorge di dove venga, quindi il dNBR
potrà sostituirlo senza toccare il motore.

Funzioni pure di ``months_since_fire``, della severità e di
:class:`PostFireBlock`.
"""

from __future__ import annotations

from limen_core import post_fire as _p
from limen_core.scoring.regional_thresholds import PostFireBlock

# The computations are those of :mod:`limen_core.post_fire`; this module keeps
# Limen's names and its configuration block.


def _params(block: PostFireBlock) -> _p.PostFireParams:
    if block.frp_saturation_mw_per_ha <= block.frp_floor_mw_per_ha:
        raise ValueError(
            "post_fire.frp_saturation_mw_per_ha must exceed frp_floor_mw_per_ha, got "
            f"{block.frp_saturation_mw_per_ha} <= {block.frp_floor_mw_per_ha}"
        )
    return _p.PostFireParams(
        peak_months=block.peak_months,
        curve_denominator=block.curve_denominator,
        window_months_max=block.window_months_max,
        severity_floor=block.severity_floor,
        frp_floor_mw_per_ha=block.frp_floor_mw_per_ha,
        frp_saturation_mw_per_ha=block.frp_saturation_mw_per_ha,
    )


def frp_severity(
    frp_density_mw_per_ha: float | None,
    *,
    post_fire: PostFireBlock,
) -> float | None:
    """Severità in [0, 1] dalla densità di FRP. ``None`` resta ``None``."""
    if frp_density_mw_per_ha is None:
        return None
    return _p.frp_severity(frp_density_mw_per_ha, params=_params(post_fire))


def severity_multiplier(severity: float | None, *, post_fire: PostFireBlock) -> float:
    """Il fattore per cui la campana viene moltiplicata, in [floor, 1]."""
    return _p.severity_multiplier(severity, params=_params(post_fire))


def post_fire_factor(
    months_since_fire: float | None,
    *,
    post_fire: PostFireBlock,
    severity: float | None = None,
) -> float:
    """Return ``F`` in [0, 1]. ``None`` (no recent fire) → 0."""
    return _p.post_fire_factor(months_since_fire, params=_params(post_fire), severity=severity)


__all__ = ["frp_severity", "post_fire_factor", "severity_multiplier"]

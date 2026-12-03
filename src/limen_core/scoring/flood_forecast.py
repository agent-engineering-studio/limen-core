"""Dynamic, multi-source flood uplift (issue #8).

Pure function: combine forward-looking flood signals — pluvial (forecast rain),
fluvial (river-discharge ratio vs normal, Open-Meteo Flood API / GloFAS) and
coastal (sea surge, Open-Meteo Marine API) — into an additive uplift for the
engine's hydrology quota H, scaled by the ISPRA static hydraulic hazard. No
I/O. Returns 0.0 whenever the static hazard or every forecast signal is
missing, so a bundle without the flood feed scores byte-identical to V1.
"""

from __future__ import annotations

from limen_core._numeric import sigmoid as _sigmoid
from limen_core.scoring.regional_thresholds import FloodForecastBlock


def flood_forecast_bonus(
    *,
    rain_72h_mm: float | None,
    river_discharge_ratio: float | None,
    coastal_surge_norm: float | None,
    flood_hazard_norm: float | None,
    macroregion: str,
    cfg: FloodForecastBlock,
) -> float:
    """Additive uplift for H = ``hazard_uplift · hazard · max(signals)``.

    Signals (each 0 when its input is absent, ``None``; a reading of 0.0 is
    a reading, and gives the sigmoid's value at 0):
    * pluvial = sigmoid((rain − center)/steepness), per macroregion;
    * fluvial = sigmoid((discharge_ratio − center)/steepness);
    * coastal = clamp01(coastal_surge_norm).
    """
    if flood_hazard_norm is None or flood_hazard_norm <= 0.0:
        return 0.0
    mr = cfg.macroregions.get(macroregion) or cfg.macroregions["italy_default"]

    # ``None`` is "not read"; 0.0 is a reading (a dry forecast, a dry river)
    # and goes through the sigmoid like any other (#26).
    pluvial = (
        _sigmoid((rain_72h_mm - mr.center_mm) / mr.steepness_mm) if rain_72h_mm is not None else 0.0
    )
    fluvial = (
        _sigmoid(
            (river_discharge_ratio - cfg.discharge_ratio_center) / cfg.discharge_ratio_steepness
        )
        if river_discharge_ratio is not None
        else 0.0
    )
    coastal = 0.0
    if coastal_surge_norm is not None:
        coastal = min(1.0, max(0.0, coastal_surge_norm))

    signal = max(pluvial, fluvial, coastal)
    bonus = cfg.hazard_uplift * flood_hazard_norm * signal
    return bonus if bonus < 1.0 else 1.0


def flood_engine_bonus(
    *,
    flood_score: float,
    coastal_surge_norm: float | None,
    flood_hazard_norm: float | None,
    cfg: FloodForecastBlock,
) -> float:
    """The uplift of H from the flood engine (#26, ``h_source: flood_engine``).

    ``bonus = hazard_uplift · max(flood_score, flood_hazard_norm · coastal)``:
    the flood engine's score (``susceptibility · max(pluvial, fluvial)``, its
    susceptibility the same ISPRA class) takes the place of
    ``flood_hazard_norm · max(pluvial, fluvial)`` of the formula, so the
    landslide H and the flood hazard read one flood model. The coastal
    signal, which the flood engine does not have, stays as in the formula.
    0 without the static hazard, as the formula: H is the ISPRA class plus
    its uplift, and a cell without the class keeps H = 0.
    """
    if flood_hazard_norm is None or flood_hazard_norm <= 0.0:
        return 0.0
    coastal = 0.0
    if coastal_surge_norm is not None:
        coastal = min(1.0, max(0.0, coastal_surge_norm))
    bonus = cfg.hazard_uplift * max(flood_score, flood_hazard_norm * coastal)
    return bonus if bonus < 1.0 else 1.0

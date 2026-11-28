"""Limen's own code, frozen: what the functions of this package must agree with.

Copied from Limen at 952edd2 (core/scoring/seismic_decay.py, post_fire.py,
wildfire/confronto.py, and classify_score of core/scoring/base.py). The
function bodies are as they are there; Limen's pydantic blocks
(``SeismicBlock``, ``SogliaPioggiaSismica``, ``PostFireBlock``,
``ClassCutoffs``, ``SeismicHistoryEvent``) are replaced by plain objects with
the same attribute names, and ``RiskLevel`` by its rank. Nothing here is
imported from Limen.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def pga_local(events: Iterable[Any], *, as_of: datetime, seismic: Any) -> float:
    tau_days = seismic.tau_days
    if tau_days <= 0:
        raise ValueError(f"tau_days must be > 0, got {tau_days}")

    max_pga = 0.0
    for ev in events:
        if ev.magnitude < seismic.min_magnitude:
            continue
        dt_days = (as_of - ev.origin_time).total_seconds() / 86_400.0
        if dt_days < 0 or dt_days > seismic.lookback_days:
            continue
        decayed = ev.pga_g * math.exp(-dt_days / tau_days)
        if decayed > max_pga:
            max_pga = decayed
    return max_pga


def seismic_factor(pga: float, *, seismic: Any) -> float:
    if pga < seismic.pga_min_g:
        return 0.0
    z = (pga - seismic.pga_threshold_g) / seismic.pga_scale_g
    z_min = (seismic.pga_min_g - seismic.pga_threshold_g) / seismic.pga_scale_g
    base = _sigmoid(z_min)
    return max(0.0, (_sigmoid(z) - base) / (1.0 - base))


def riduzione_soglia_pioggia(events: Iterable[Any], *, as_of: datetime, seismic: Any) -> float:
    soglia = seismic.soglia_pioggia
    if soglia is None:
        return 0.0
    massimo = 0.0
    for ev in events:
        if ev.magnitude < seismic.min_magnitude:
            continue
        dt_days = (as_of - ev.origin_time).total_seconds() / 86_400.0
        if dt_days < 0 or dt_days > soglia.lookback_giorni:
            continue
        recupero = math.exp(-dt_days / soglia.memoria_giorni)
        peso = seismic_factor(ev.pga_g, seismic=seismic) * recupero
        massimo = max(massimo, peso)
    return float(soglia.riduzione_max * massimo)


def frp_severity(frp_density_mw_per_ha: float | None, *, post_fire: Any) -> float | None:
    if frp_density_mw_per_ha is None:
        return None
    lo = post_fire.frp_floor_mw_per_ha
    hi = post_fire.frp_saturation_mw_per_ha
    if hi <= lo:
        raise ValueError(
            f"post_fire.frp_saturation_mw_per_ha must exceed frp_floor_mw_per_ha, got {hi} <= {lo}"
        )
    if frp_density_mw_per_ha <= lo:
        return 0.0
    if frp_density_mw_per_ha >= hi:
        return 1.0
    return float((frp_density_mw_per_ha - lo) / (hi - lo))


def severity_multiplier(severity: float | None, *, post_fire: Any) -> float:
    if severity is None:
        return 1.0
    floor = post_fire.severity_floor
    clamped = min(max(severity, 0.0), 1.0)
    return float(floor + (1.0 - floor) * clamped)


def post_fire_factor(
    months_since_fire: float | None, *, post_fire: Any, severity: float | None = None
) -> float:
    if months_since_fire is None:
        return 0.0
    if months_since_fire < 0 or months_since_fire > post_fire.window_months_max:
        return 0.0
    if post_fire.curve_denominator <= 0:
        raise ValueError(
            f"post_fire.curve_denominator must be > 0, got {post_fire.curve_denominator}"
        )
    bell = math.exp(
        -((months_since_fire - post_fire.peak_months) ** 2) / post_fire.curve_denominator
    )
    return bell * severity_multiplier(severity, post_fire=post_fire)


@dataclass(frozen=True, slots=True)
class Esito:
    componente: str
    n: int
    bias: float
    mae: float
    rmse: float
    r: float | None
    stessa_classe: float | None = None
    sopra: float | None = None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def classify_score(score: float, cutoffs: Any) -> int:
    """Limen's classify_score, returning the rank of the RiskLevel (None_ = 0 ... VeryHigh = 4)."""
    if score < cutoffs.low.lo:
        return 0
    if score < cutoffs.moderate.lo:
        return 1
    if score < cutoffs.high.lo:
        return 2
    if score < cutoffs.very_high.lo:
        return 3
    return 4


def classe_fwi(fwi: float, *, normalisation_max: float, cutoffs: Any) -> int:
    return classify_score(min(max(fwi, 0.0) / normalisation_max, 1.0), cutoffs)


def confronta(
    coppie: dict[str, list[tuple[float, float]]], *, normalisation_max: float, cutoffs: Any
) -> list[Esito]:
    out: list[Esito] = []
    for componente, valori in coppie.items():
        if not valori:
            continue
        nostri = [a for a, _ in valori]
        rif = [b for _, b in valori]
        diff = [a - b for a, b in valori]
        n = len(valori)
        stessa = sopra = None
        if componente == "fwi":
            classi = [
                (
                    classe_fwi(a, normalisation_max=normalisation_max, cutoffs=cutoffs),
                    classe_fwi(b, normalisation_max=normalisation_max, cutoffs=cutoffs),
                )
                for a, b in valori
            ]
            stessa = sum(1 for a, b in classi if a == b) / n
            sopra = sum(1 for a, b in classi if a > b) / n
        out.append(
            Esito(
                componente=componente,
                n=n,
                bias=sum(diff) / n,
                mae=sum(abs(d) for d in diff) / n,
                rmse=math.sqrt(sum(d * d for d in diff) / n),
                r=_pearson(nostri, rif),
                stessa_classe=stessa,
                sopra=sopra,
            )
        )
    return out


# --- agents/executors/fire_check.py, Limen at 46c2a5b -------------------------
#
# `_QUERY_SQL` emulated on plain rows (`fire_check_rows`), then the loop of
# `FireCheckExecutor.run` as it is there (`fire_check_loop`). The emulation keeps
# the SQL's choices: the window `[oldest, oggi]` on both sources, the DISTINCT ON
# of the newest perimeter (the first row of that day here, where the SQL takes
# any), the days confirmed over the whole AOI, the FULL JOIN of the two.


def fire_check_rows(
    perimeters: list[tuple[str, Any, float | None]],
    detections: list[tuple[str, Any]],
    detections_per_day: dict[Any, int],
    *,
    min_hotspots: int,
    oldest: Any,
    oggi: Any,
) -> list[dict[str, Any]]:
    perimetri: dict[str, tuple[Any, float | None]] = {}
    for cell, day, density in perimeters:
        if not oldest <= day <= oggi:
            continue
        if cell not in perimetri or day > perimetri[cell][0]:
            perimetri[cell] = (day, density)
    giorni = {d for d, n in detections_per_day.items() if oldest <= d <= oggi and n >= min_hotspots}
    punti: dict[str, Any] = {}
    for cell, day in detections:
        if day in giorni and (cell not in punti or day > punti[cell]):
            punti[cell] = day
    rows = []
    for cell in [*perimetri, *(c for c in punti if c not in perimetri)]:
        p = perimetri.get(cell)
        rows.append(
            {
                "cell_id": cell,
                "data_perimetro": None if p is None else p[0],
                "densita": None if p is None else p[1],
                "data_punti": punti.get(cell),
            }
        )
    return rows


def fire_check_loop(
    rows: list[dict[str, Any]], *, oggi: Any, post_fire: Any, frp_severity: Any
) -> dict[str, tuple[float, float | None]]:
    per_cella: dict[str, tuple[float, float | None]] = {}
    for r in rows:
        date_note = [d for d in (r["data_perimetro"], r["data_punti"]) if d is not None]
        ultima = max(date_note)
        mesi = max(0.0, (oggi - ultima).days / 30.0)
        if mesi > post_fire.window_months_max:
            continue
        densita = r["densita"] if r["data_perimetro"] == ultima else None
        per_cella[r["cell_id"]] = (
            mesi,
            frp_severity(densita, post_fire=post_fire) if densita is not None else None,
        )
    return per_cella

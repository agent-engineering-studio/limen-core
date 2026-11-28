"""Limen's verification code, frozen: what ``limen_core.verification`` must agree with.

Copied from Limen at f92fbcb: ``cli/backtest_cosismico.auc``,
``cli/misura_swi.auc_appaiata``, ``ml/misure.auc`` and ``auc_stratificata``
(the sample object replaced by three arrays), ``ml/metrics.hit_rate_far``,
``tss``, ``threshold_sweep`` and ``mean_lead_time_hours``,
``ml/shadow.reliability_bins``, and ``core/verifiche/esito.py``. The bodies
are as they are there. Nothing is imported from Limen.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import numpy.typing as npt


def cosismico_auc(casi: npt.ArrayLike, controlli: npt.ArrayLike) -> float | None:
    a = np.asarray(casi, dtype=float)
    b = np.asarray(controlli, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return None
    valori = np.concatenate([a, b])
    ordine = np.argsort(valori, kind="mergesort")
    ranghi = np.empty(valori.size, dtype=float)
    ordinati = valori[ordine]
    inizi = np.flatnonzero(np.r_[True, ordinati[1:] != ordinati[:-1]])
    fini = np.r_[inizi[1:], ordinati.size]
    medi = (inizi + fini - 1) / 2.0 + 1.0
    ranghi[ordine] = np.repeat(medi, fini - inizi)
    u = ranghi[: a.size].sum() - a.size * (a.size + 1) / 2.0
    return float(u / (a.size * b.size))


def auc_appaiata(gruppi: Sequence[tuple[list[float], list[float]]]) -> tuple[float | None, int]:
    punti = 0.0
    coppie = 0
    for frane, ctrl in gruppi:
        for f in frane:
            for k in ctrl:
                punti += 1.0 if f > k else 0.5 if f == k else 0.0
                coppie += 1
    return (punti / coppie if coppie else None), coppie


def misure_auc(valori: npt.NDArray[np.float64], positive: npt.NDArray[np.bool_]) -> float | None:
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ordine = np.argsort(valori, kind="mergesort")
    ordinati = valori[ordine]
    ranghi = np.empty(len(valori), dtype=float)
    i = 0
    while i < len(ordinati):
        j = i
        while j + 1 < len(ordinati) and ordinati[j + 1] == ordinati[i]:
            j += 1
        ranghi[ordine[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    somma = float(ranghi[positive].sum())
    return (somma - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auc_stratificata(
    valori: npt.NDArray[np.float64], positive: npt.NDArray[np.bool_], strati: npt.NDArray[Any]
) -> tuple[float | None, int]:
    somma = 0.0
    pesi = 0.0
    usati = 0
    for s in np.unique(strati):
        dentro = strati == s
        p = positive[dentro]
        n_pos = int(p.sum())
        n_neg = len(p) - n_pos
        a = misure_auc(valori[dentro], p)
        if a is None:
            continue
        peso = float(n_pos * n_neg)
        somma += a * peso
        pesi += peso
        usati += 1
    return (somma / pesi if pesi else None), usati


def hit_rate_far(y_true: Any, y_prob: Any, *, threshold: float) -> tuple[float, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tp = int(((yp == 1) & (yt == 1)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum())
    hit_rate = tp / (tp + fn) if (tp + fn) else 0.0
    far = fp / (fp + tp) if (fp + tp) else 0.0
    return float(hit_rate), float(far)


def tss(y_true: Any, y_prob: Any, *, threshold: float) -> tuple[float, float, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tp = int(((yp == 1) & (yt == 1)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum())
    tn = int(((yp == 0) & (yt == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return float(sens + spec - 1.0), float(sens), float(spec)


def threshold_sweep(
    y_true: Any, y_prob: Any, *, recall_targets: Sequence[float] = (0.5, 0.7, 0.9)
) -> list[dict[str, float]]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    positives = yp[yt == 1]
    out: list[dict[str, float]] = []
    for target in recall_targets:
        if positives.size == 0:
            out.append({"recall_target": float(target), "threshold": 1.0})
            continue
        threshold = float(np.quantile(positives, 1.0 - target))
        hit, far = hit_rate_far(yt, yp, threshold=threshold)
        skill, sens, spec = tss(yt, yp, threshold=threshold)
        out.append(
            {
                "recall_target": float(target),
                "threshold": threshold,
                "hit_rate": hit,
                "far": far,
                "tss": skill,
                "sensitivity": sens,
                "specificity": spec,
            }
        )
    return out


def mean_lead_time_hours(
    valuation_times: Sequence[datetime], event_times: Sequence[datetime], *, hits: Sequence[bool]
) -> float:
    deltas: list[float] = []
    for vt, et, hit in zip(valuation_times, event_times, hits, strict=True):
        if not hit:
            continue
        delta = (et - vt).total_seconds() / 3600.0
        if delta > 0:
            deltas.append(delta)
    return sum(deltas) / len(deltas) if deltas else 0.0


def reliability_bins(
    pairs: list[tuple[float, bool]], *, n_bins: int = 10
) -> list[tuple[float, float, float, float, int]]:
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for p, obs in pairs:
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        buckets.setdefault(idx, []).append((p, obs))
    out: list[tuple[float, float, float, float, int]] = []
    for i in range(n_bins):
        b = buckets.get(i)
        if not b:
            continue
        preds = [p for p, _ in b]
        n_obs = sum(1 for _, o in b if o)
        out.append((i / n_bins, (i + 1) / n_bins, sum(preds) / len(preds), n_obs / len(b), len(b)))
    return out


_RANGO = {None: 0, "None": 0, "Low": 1, "Moderate": 2, "High": 3, "VeryHigh": 4}
ANTICIPO_MINIMO_ORE = 6
INIZIO_FONDO = timedelta(days=10)


def anticipo_sopra_fondo(misura: dict[str, Any]) -> tuple[float, str] | None:
    fondo = misura.get("fondo_classe_max")
    sopra = [c for c in misura.get("corse") or [] if _RANGO.get(c.get("classe"), 0) > _RANGO[fondo]]
    if not sopra:
        return None
    evento = datetime.fromisoformat(misura["evento"])
    prima = min(datetime.fromisoformat(c["run_at"]) for c in sopra)
    classe = max((c["classe"] for c in sopra), key=lambda k: _RANGO[k])
    return (evento - prima).total_seconds() / 3600, classe


def esito(misura: dict[str, Any]) -> tuple[str, str]:
    evento = datetime.fromisoformat(misura["evento"])
    storico = misura.get("storico_dal")
    if storico is None or datetime.fromisoformat(storico) > evento:
        return "non_verificabile", "evento prima dello storico delle previsioni"
    partizioni = misura.get("partizioni_dal")
    if (
        partizioni is not None
        and datetime.fromisoformat(partizioni).replace(tzinfo=evento.tzinfo) > evento - INIZIO_FONDO
    ):
        return "non_verificabile", "il fondo dei giorni prima non è più nello storico"
    if not misura.get("celle"):
        return "non_verificabile", "comune senza celle valutate"
    if misura.get("pericolo_valutato") is False:
        return "non_verificabile", "il pericolo non è stato valutato nei giorni prima"
    if misura.get("fondo_valutato") is False:
        return "non_verificabile", "il fondo dei giorni prima non è stato valutato"
    if (
        misura.get("adesso_non_misurato")
        and not misura.get("adesso_misurato")
        and not misura.get("corse")
    ):
        return "non_verificabile", "dato meteo mancante nelle ore prima"

    fondo = misura.get("fondo_classe_max")
    prevista = misura.get("classe_prevista_max")
    sopra = anticipo_sopra_fondo(misura)
    if sopra is not None and sopra[0] >= ANTICIPO_MINIMO_ORE:
        ore, classe = sopra
        return "anticipata", f"{classe} previsto {ore:.0f} h prima, sopra un fondo {fondo}"

    adesso = misura.get("adesso_classe_max")
    primo = misura.get("adesso_primo_moderato")
    if (
        _RANGO[adesso] > _RANGO[fondo]
        and primo is not None
        and datetime.fromisoformat(primo) < evento
    ):
        return "contemporanea", f"lo sweep orario era salito a {adesso} prima dell'evento"
    if misura.get("previsione_valutata") is False and not misura.get("corse"):
        return "non_verificabile", "nessuna corsa previsionale riuscita puntava all'evento"
    return "mancata", f"previsione massima {prevista}, fondo {fondo}"

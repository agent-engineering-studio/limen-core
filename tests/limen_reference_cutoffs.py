"""Limen's cutoffs at an alert budget, frozen: what ``limen_core.verification`` must agree with.

Copied from Limen at 68ef868: ``cli/backtest._soglia_a_carico`` and
``cli/backtest._soglia_quota``. The bodies are as they are there; numbers
already published depend on them. Nothing is imported from Limen.
"""

from __future__ import annotations

import heapq
import math
from array import array


def soglia_a_carico(valori: list[float], carico: float) -> tuple[float, float]:
    ordinati = sorted(valori, reverse=True)
    k = max(1, round(carico * len(ordinati)))
    soglia = ordinati[k - 1] if ordinati else 0.0
    if soglia <= 0.0:
        soglia = min((x for x in ordinati if x > 0.0), default=math.inf)
    effettivo = sum(x >= soglia for x in ordinati) / len(ordinati) if ordinati else 0.0
    return soglia, effettivo


def soglia_quota(per_ora: list[array[float]], quota: float) -> float:
    n = sum(len(r) for r in per_ora)
    k = round(quota * n)
    if k == 0:
        return math.inf
    primi = heapq.nlargest(k + 1, (v for r in per_ora for v in r))
    soglia = primi[k - 1]
    if len(primi) > k and primi[k] == soglia:
        soglia = min((v for v in primi[:k] if v > soglia), default=math.inf)
    return soglia if soglia > 0.0 else math.inf

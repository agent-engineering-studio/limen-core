"""Dove cade un FWI nella distribuzione del suo luogo e del suo mese.

Funzioni pure: niente database, niente rete. Le usa `limen fwi-climatology`
per riassumere anni di catena in 21 quantili, e l'API per dire a che
percentile cade il valore di oggi.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from fwi_chain.climatology import QUANTILE_LEVELS, node_ceiling
from fwi_chain.climatology import percentile as _percentile
from fwi_chain.climatology import quantiles as _quantiles

if TYPE_CHECKING:
    from limen_core.scoring.regional_thresholds import TettoPerNodoBlock

# The computations are those of ``fwi_chain.climatology``; this module keeps
# Limen's names and messages.

#: I livelli dei quantili salvati: 0, 5, …, 100.
LIVELLI: tuple[float, ...] = QUANTILE_LEVELS


def quantili(valori: Sequence[float]) -> list[float]:
    """I 21 quantili di ``valori``, con interpolazione lineare fra i ranghi."""
    if not valori:
        raise ValueError("servono valori per una distribuzione")
    return _quantiles(valori)


def percentile(valore: float, q: Sequence[float]) -> float:
    """A che percentile (0–100) cade ``valore`` fra i quantili ``q``.

    Un tratto piatto vale il suo centro.
    """
    if len(q) != len(LIVELLI):
        raise ValueError(f"attesi {len(LIVELLI)} quantili, arrivati {len(q)}")
    return _percentile(valore, q)


def tetto_del_nodo(
    per_mese: Mapping[int, Sequence[float]], blocco: TettoPerNodoBlock, massimo: float
) -> float | None:
    """Il FWI che vale 1 in questo nodo (#476); ``None`` senza climatologia dei mesi chiesti."""
    return node_ceiling(
        per_mese,
        quantile=blocco.quantile,
        months=blocco.mesi,
        minimum=blocco.minimo,
        maximum=massimo,
    )

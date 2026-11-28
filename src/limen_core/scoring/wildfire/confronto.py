"""La nostra catena FWI accanto a quella ufficiale (#280): solo numeri.

Puro: riceve coppie (nostro, riferimento) per componente e restituisce scarto
medio, errore assoluto e quadratico, correlazione, e per l'FWI l'accordo di
classe con le stesse bande che il motore usa (`wildfire.yaml`, cutoff di
classe sull'FWI normalizzato). Nessun I/O, nessun effetto sul punteggio.
"""

from __future__ import annotations

from dataclasses import dataclass

from limen_core import agreement as _a
from limen_core.models.risk import RiskLevel
from limen_core.scoring.base import classify_score
from limen_core.scoring.regional_thresholds import ClassCutoffs


@dataclass(frozen=True, slots=True)
class Esito:
    componente: str
    n: int
    #: Media di nostro meno riferimento: positivo vuol dire che sovrastimiamo.
    bias: float
    mae: float
    rmse: float
    #: Pearson; ``None`` con meno di tre coppie o varianza nulla.
    r: float | None
    #: Solo per l'FWI: quota di coppie nella stessa classe, e quota con il
    #: nostro sopra di almeno una classe (la direzione che allarma).
    stessa_classe: float | None = None
    sopra: float | None = None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    return _a.pearson(xs, ys)


_ORDINE = {
    RiskLevel.None_: 0,
    RiskLevel.Low: 1,
    RiskLevel.Moderate: 2,
    RiskLevel.High: 3,
    RiskLevel.VeryHigh: 4,
}


def classe_fwi(fwi: float, *, normalisation_max: float, cutoffs: ClassCutoffs) -> RiskLevel:
    """La classe dell'FWI normalizzato: quella che il motore darebbe a una cella in cui
    combustibile e pendenza sono al massimo (base + fuel + slope = 1)."""
    return classify_score(min(max(fwi, 0.0) / normalisation_max, 1.0), cutoffs)


def confronta(
    coppie: dict[str, list[tuple[float, float]]],
    *,
    normalisation_max: float,
    cutoffs: ClassCutoffs,
) -> list[Esito]:
    """:func:`limen_core.agreement.compare` con le classi del motore e i nomi di Limen."""

    def rango(fwi: float) -> int:
        return _ORDINE[classe_fwi(fwi, normalisation_max=normalisation_max, cutoffs=cutoffs)]

    return [
        Esito(
            componente=a.component,
            n=a.n,
            bias=a.bias,
            mae=a.mae,
            rmse=a.rmse,
            r=a.r,
            stessa_classe=a.same_class,
            sopra=a.above,
        )
        for a in _a.compare(coppie, classify=rango)
    ]


__all__ = ["Esito", "classe_fwi", "confronta"]

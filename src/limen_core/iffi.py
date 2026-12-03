"""How far to trust the IFFI landslide inventory in a municipality or a region.

IFFI is not the same all over Italy: some regions date a fifth of their
landslides to the day and others almost none, some edited their records in
the last few years and others did not, and a low density can mean geology or
landslides never surveyed. ``ispra_idrogeo.reliability`` measures this from a
table shipped in the package (no network): how many landslides are mapped per
km² of land in landslide hazard P3+P4, here and in Italy, whether the
inventory is thin (``Reliability.thin``, a municipality judged by its
province), and the sentence that says it (``Reliability.reading``). Here it
becomes a model to show **next to** the IFFI contribution of a score.

To show, and since #22 to weigh if asked: :meth:`IffiReliability.per_bundle`
is what the landslide engine reads (``CellFeatureBundle.iffi_inventario``).
The engine always reports the IFFI stratum of the cell; it divides the IFFI
density by the reliability only with ``static.iffi_affidabilita.attiva`` in
the calibration, off by default until a backtest measures it.

**The field names stay in Italian.** :class:`IffiReliability` keeps the
names it had in Limen (``livello``, ``codice``, ``frane``, ``lettura``,
``lettura_en``, ``fonte``, ...): they are the JSON contract of Limen's REST
API and of its frontend, they are named in its prompts, and the grounding
rules of :mod:`limen_core.idrogeo_grounding` (``LIMEN_RULES``) check numbers
against them. Renaming one breaks all four.

Needs the ``idrogeo`` extra (``pip install "limen-core[idrogeo]"``):
``ispra_idrogeo`` is imported with this module.
"""

from __future__ import annotations

from typing import Literal

from ispra_idrogeo.reliability import NOT_MEASURED_IT, reliability
from pydantic import BaseModel, ConfigDict

from limen_core.models.risk import IffiInventario

Level = Literal["comuni", "regioni"]


class IffiReliability(BaseModel):
    """The reliability of IFFI in an area, with its words in Italian and in English."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    livello: Level
    codice: str
    nome: str | None
    frane: int
    densita_km2: float | None
    #: Shares from 0 to 1 of the IFFI landslides of the area; ``None`` when there are none.
    quota_datate: float | None
    quota_al_giorno: float | None
    frane_al_giorno: int
    quota_modificate_dal_2021: float | None
    frane_iffi_al_giorno_dal_2018: int
    eventi_dal_2018: int
    #: IFFI landslides per km² of land in landslide hazard P3+P4: here, in
    #: Italy, and the ratio of the two. ``None`` under 1 km² in hazard.
    frane_per_km2_pericolo: float | None = None
    italia_per_km2_pericolo: float | None = None
    rispetto_italia: float | None = None
    #: The same two figures for the province of a municipality: a municipality
    #: is judged on these, because its own ratio follows the shape of its map.
    provincia_per_km2_pericolo: float | None = None
    provincia_rispetto_italia: float | None = None
    #: Under ``ispra_idrogeo.reliability.THIN`` of Italy: a low IFFI density
    #: here may mean "little surveyed".
    inventario_scarso: bool = False
    lettura: str
    lettura_en: str
    non_misurato: tuple[str, ...] = NOT_MEASURED_IT
    #: The day ispra-idrogeo built the table.
    aggiornata_al: str
    fonte: str

    @property
    def rispetto_giudicato(self) -> float | None:
        """The share of Italy's landslides per km² of hazard land this area is judged by.

        A municipality is judged by its province (``Reliability.judged``).
        """
        if self.livello == "comuni":
            return self.provincia_rispetto_italia
        return self.rispetto_italia

    def per_bundle(self) -> IffiInventario:
        """What the landslide engine reads of it (#22): ``CellFeatureBundle.iffi_inventario``."""
        return IffiInventario(
            rispetto_italia=self.rispetto_giudicato, scarso=self.inventario_scarso
        )


def iffi_reliability(level: Level, code: str | int | None) -> IffiReliability | None:
    """The reliability of IFFI in the area with this ISTAT code, or ``None``.

    ``None`` when the code is missing, is not a number, or is not in the table.
    """
    if code is None:
        return None
    try:
        r = reliability(level, int(code))
    except (TypeError, ValueError):
        return None
    on_the_day = round((r.day_share or 0.0) * r.landslides)
    return IffiReliability(
        livello=level,
        codice=str(code),
        nome=r.name,
        frane=r.landslides,
        densita_km2=r.density_per_km2,
        quota_datate=r.dated_share,
        quota_al_giorno=r.day_share,
        frane_al_giorno=on_the_day,
        quota_modificate_dal_2021=r.edited_since_2021_share,
        frane_iffi_al_giorno_dal_2018=r.iffi_day_since_2018,
        eventi_dal_2018=r.events_since_2018,
        frane_per_km2_pericolo=r.landslides_per_hazard_km2,
        italia_per_km2_pericolo=r.italy_per_hazard_km2,
        rispetto_italia=r.vs_italy,
        provincia_per_km2_pericolo=r.province_per_hazard_km2,
        provincia_rispetto_italia=r.province_vs_italy,
        inventario_scarso=r.thin,
        lettura=r.reading("it"),
        lettura_en=r.reading("en"),
        aggiornata_al=r.built_on,
        fonte=r.source,
    )


__all__ = ["NOT_MEASURED_IT", "IffiReliability", "Level", "iffi_reliability"]

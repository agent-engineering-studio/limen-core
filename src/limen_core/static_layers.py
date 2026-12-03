"""The static layers of a cell, from the values the libraries read (#28).

``StaticFactors`` holds slope, TWI, lithology, imperviousness and tree cover;
the libraries read the layers they come from, and this module turns what
they answer into those fields, with the layer and its edition. Pure
functions, no I/O: fetching is the caller's.

* **Slope and lithology** of a point: ``ispra_idrogeo`` asks IdroGEO's open
  WMS (``IdroGEO.hazard_at(lat, lon, lithology=True)``) about the layers
  :data:`SLOPE_LAYER` (degrees, ``-9999`` at sea) and :data:`LITHOLOGY_LAYER`
  (the 1:100,000 lithological map of ISPRA). :func:`from_point_hazard`.
* **Imperviousness and tree cover**: the ``land_cover`` reading of
  :mod:`limen_core.evidence` asks the EEA ImageServer through
  ``imageserver-export`` (``HRL_ImperviousnessDensity_2018``,
  ``HRL_TreeCoverDensity_2018``, percentages). :func:`from_land_cover`.
* **TWI**: ``ln(a / tan β)`` from the specific catchment area and the slope,
  :func:`twi`. The flow accumulation needs a DEM (TINITALY, 10 m):
  :mod:`limen_core.terrain` computes it from the grid the caller reads.

Not measured is ``None``, never 0: a sea pixel, a sentinel, a layer that
answered nothing. :func:`with_layers` puts the values into a
``StaticFactors``; the engine lists the layers a cell does not have in
``StaticBreakdown.strati_ignoti``. None of them changes S: ``slope`` was
already a term, and the others wait for a susceptibility model validated on
held-out areas (:mod:`limen_core.susceptibility`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final

from limen_core.models.risk import LayerSource, StaticFactors

#: IdroGEO's slope layer, in degrees (``acclivita``; ``-9999`` where it has no data).
SLOPE_LAYER: Final = "idrogeo:slope10"
#: ISPRA's 1:100,000 lithological map, as IdroGEO publishes it.
LITHOLOGY_LAYER: Final = "idrogeo:idrogeo_litologia_100k"

#: The classes of :data:`LITHOLOGY_LAYER`, by their Italian title (``titolo_ita``):
#: the rules of the layer's legend (WMS ``GetLegendGraphic``), read on 2026-12-03.
LITHOLOGY_CLASSES: Final = frozenset(
    {
        "Depositi antropici",
        "Depositi alluvionali e marini",
        "Depositi di spiaggia",
        "Depositi glaciali",
        "Evaporiti",
        "Laghi e ghiacciai",
        "Lave e basalti",
        "Marne",
        "Materiale rimobilitato (frane)",
        "Mélange caotico",
        "Rocce sedimentarie calcareo-silico-marnose",
        "Rocce carbonatiche",
        "Sedimenti clastici sciolti",
        "Rocce intrusive",
        "Rocce metamorfiche non scistose",
        "Rocce piroclastiche",
        "Rocce metamorfiche scistose",
        "Rocce sedimentarie silico-clastiche (Flysch)",
        "Rocce clastiche cementate",
    }
)

#: The ``code`` and the English title (``titolo_eng``) of a lithology, as the
#: layer answers them, to its class: read from its answers at 400 sample
#: points over Italy on 2026-12-03. Five classes did not turn up (Depositi
#: antropici, di spiaggia, Evaporiti, Laghi e ghiacciai, Materiale
#: rimobilitato): they are read by their Italian title only.
_LITHOLOGY_ANSWERS: Final = (
    ("Al", "Alluvial and marine deposits", "Depositi alluvionali e marini"),
    ("Gd", "Glacial drift", "Depositi glaciali"),
    ("Lb", "Lavas and basalts", "Lave e basalti"),
    ("M", "Marlstone", "Marne"),
    ("CM", "Chaotic mélange", "Mélange caotico"),
    ("Cr", "Carbonate rocks", "Rocce carbonatiche"),
    ("Ccr", "Consolidated clastic rocks", "Rocce clastiche cementate"),
    ("Ir", "Intrusive rocks", "Rocce intrusive"),
    ("Nsr", "Non-schistose metamorphic rocks", "Rocce metamorfiche non scistose"),
    ("Sr", "Schistose metamorphic rocks", "Rocce metamorfiche scistose"),
    ("Pr", "Pyroclastic rocks", "Rocce piroclastiche"),
    ("SM", "Mixed sedimentary rocks", "Rocce sedimentarie calcareo-silico-marnose"),
    ("Ssr", "Siliciclastic sedimentary rocks", "Rocce sedimentarie silico-clastiche (Flysch)"),
    ("Ucr", "Unconsolidated clastic rocks", "Sedimenti clastici sciolti"),
)
LITHOLOGY_CODES: Final[Mapping[str, str]] = {code: ita for code, _, ita in _LITHOLOGY_ANSWERS}
_BY_TITLE: Final[Mapping[str, str]] = {
    **{eng: ita for _, eng, ita in _LITHOLOGY_ANSWERS},
    **{ita: ita for ita in LITHOLOGY_CLASSES},
}

#: The Copernicus Land layers whose value is a percentage, by the field it fills.
PERCENT_FIELDS: Final[Mapping[str, str]] = {
    "HRL_ImperviousnessDensity_2018": "imperviousness_norm",
    "HRL_TreeCoverDensity_2018": "tree_cover_norm",
}


def slope_deg(value: float | None) -> float | None:
    """A slope in degrees, or ``None`` when the layer has none there.

    ``None``, NaN, a negative value (the ``-9999`` of the sea) or one above 90
    is not a slope.
    """
    if value is None or not math.isfinite(value) or not 0.0 <= value <= 90.0:
        return None
    return float(value)


def twi(specific_catchment_area_m: float | None, slope: float | None) -> float | None:
    """The topographic wetness index ``ln(a / tan β)`` (Beven and Kirkby, 1979).

    ``specific_catchment_area_m`` is the upslope area drained per unit of
    contour width (m²/m), from the DEM's flow accumulation; ``slope`` in
    degrees. ``None`` when either is missing, the area is not positive or the
    ground is flat: on a flat cell the index is infinite, and the floor a
    model gives ``tan β`` there is the caller's choice, not a hidden one.
    """
    if specific_catchment_area_m is None or slope is None:
        return None
    if not math.isfinite(specific_catchment_area_m) or specific_catchment_area_m <= 0:
        return None
    beta = slope_deg(slope)
    if beta is None or beta <= 0.0 or beta >= 90.0:
        return None
    return math.log(specific_catchment_area_m / math.tan(math.radians(beta)))


def percent_share(value: float | None) -> float | None:
    """A Copernicus percentage (0-100) as a share (0-1); ``None`` outside 0-100.

    The layers mark the sea and the pixels outside their area with values
    above 100 (254, 255): those are not measured, not 100 %.
    """
    if value is None or not math.isfinite(value) or not 0.0 <= value <= 100.0:
        return None
    return float(value) / 100.0


def lithology_class(title: str | None = None, code: str | None = None) -> str | None:
    """The class of :data:`LITHOLOGY_CLASSES` a lithology answer names, or ``None``.

    By its ``code`` when :data:`LITHOLOGY_CODES` knows it, else by its title,
    Italian or English (``PointHazard.lithology`` is the English one when the
    layer gives it). A title of another map, or none, is ``None``: unknown.
    """
    if code is not None and code.strip() in LITHOLOGY_CODES:
        return LITHOLOGY_CODES[code.strip()]
    if title is None:
        return None
    return _BY_TITLE.get(" ".join(title.split()))


def from_land_cover(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The field a ``land_cover`` evidence answer fills, with its source.

    ``answer`` is what :mod:`limen_core.evidence` returns for the reading:
    ``layer``, ``edition``, ``mean`` (a percentage, ``None`` when no pixel of
    the box held data). Returns ``{field: share, "layer_sources": {field:
    source}}``; the share is ``None`` when the layer had nothing there. An
    answer of a layer that is not a percentage returns ``{}``.
    """
    layer = str(answer.get("layer") or "")
    field = PERCENT_FIELDS.get(layer)
    if field is None:
        return {}
    mean = answer.get("mean")
    edition = answer.get("edition")
    return {
        field: percent_share(None if mean is None else float(mean)),
        "layer_sources": {
            field: LayerSource(layer=layer, edition=None if edition is None else str(edition))
        },
    }


def from_point_hazard(found: Any) -> dict[str, Any]:
    """Slope and lithology from an ``ispra_idrogeo`` ``PointHazard`` (or its dict).

    ``lithology`` (the title as the layer gives it) and ``lithology_class``
    are filled only when the point was asked with ``lithology=True``; without
    it they are ``None`` and carry no source. IdroGEO does not say the year
    of these layers: their edition is ``None``.
    """

    def get(name: str) -> Any:
        return found.get(name) if isinstance(found, Mapping) else getattr(found, name, None)

    raw_slope = get("slope_deg")
    title = get("lithology")
    code = get("lithology_code")
    out: dict[str, Any] = {
        "slope_deg": slope_deg(None if raw_slope is None else float(raw_slope)),
        "layer_sources": {"slope_deg": LayerSource(layer=SLOPE_LAYER)},
    }
    if title is not None or code is not None:
        out["lithology"] = title
        out["lithology_class"] = lithology_class(title, code)
        out["layer_sources"]["lithology_class"] = LayerSource(layer=LITHOLOGY_LAYER)
    return out


def with_layers(static: StaticFactors, *readings: Mapping[str, Any]) -> StaticFactors:
    """``static`` with the fields of ``readings`` (from the functions above), validated.

    Later readings win; ``layer_sources`` are merged, not replaced. A field
    the readings set to ``None`` becomes unknown: the layer was read and had
    nothing there.
    """
    data = static.model_dump()
    sources = dict(static.layer_sources)
    for reading in readings:
        for key, value in reading.items():
            if key == "layer_sources":
                sources.update(value)
            else:
                data[key] = value
    data["layer_sources"] = sources
    return StaticFactors.model_validate(data)


__all__ = [
    "LITHOLOGY_CLASSES",
    "LITHOLOGY_CODES",
    "LITHOLOGY_LAYER",
    "PERCENT_FIELDS",
    "SLOPE_LAYER",
    "from_land_cover",
    "from_point_hazard",
    "lithology_class",
    "percent_share",
    "slope_deg",
    "twi",
    "with_layers",
]

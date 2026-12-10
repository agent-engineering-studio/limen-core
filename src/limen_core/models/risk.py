"""Risk-domain DTOs.

These are the *only* types the deterministic engine reads from and
writes to. They are intentionally side-effect-free Pydantic v2 models
so:

* the engine stays a pure function of its inputs;
* assembling the bundle (DB queries, Open-Meteo / INGV / EFFIS fetches)
  is a separate concern that can be tested independently in Phase 4;
* the V2 ML engine can be a drop-in by consuming the same
  ``CellFeatureBundle``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any, Generic, Literal, Self, TypeVar

from limen_common import Reliability, weakest
from pydantic import BaseModel, ConfigDict, Field, model_validator

from limen_core.models.hazard import HazardType
from limen_core.models.sensor import SensorFeatures


class RiskLevel(StrEnum):
    """Five-class classification used by the V1 engine.

    Member names follow the project spec: ``None_`` (Python's ``None``
    is a reserved keyword, so a trailing underscore), ``Low``,
    ``Moderate``, ``High``, ``VeryHigh``. Values are the human-readable
    forms used in API responses and JSON dumps.
    """

    None_ = "None"
    Low = "Low"
    Moderate = "Moderate"
    High = "High"
    VeryHigh = "VeryHigh"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
class LayerSource(_Frozen):
    """Where a static value was read (#28): the layer, and the year it describes.

    ``edition`` is the reference year of the layer (``"2018"`` for
    ``HRL_ImperviousnessDensity_2018``), ``None`` when the layer names none:
    not known, never "today". A 2018 map is not read as this year's.
    """

    layer: str = Field(..., min_length=1)
    edition: str | None = None


class StaticFactors(_Frozen):
    """Per-cell static factors (mirror of ``cell_static_factors`` columns).

    Every field is optional: when the underlying source isn't yet
    populated (DEM / CORINE / lithology pipelines land later), the
    engine must degrade — not crash.
    """

    cell_id: str
    susc_ispra: float | None = Field(default=None, ge=0.0, le=1.0)
    iffi_density_500: float | None = Field(default=None, ge=0.0)
    distance_to_iffi_m: float | None = Field(default=None, ge=0.0)
    slope_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    aspect_deg: float | None = Field(default=None, ge=0.0, le=360.0)
    elevation_m: float | None = None
    twi: float | None = None
    curvature: float | None = None
    lithology: str | None = None
    litho_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    landuse_code: str | None = None
    pai_class_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    # Phase 12+ — ISPRA Mosaicatura Idraulica, mapped onto the same
    # AA/P1..P4 ladder as PAI. NULL = unknown; the landslide engine treats
    # unknown as H = 0 and says so (`pericolo_idraulico` False, #21), the
    # flood engine as its `susceptibility.unmapped` floor -- "not studied" is
    # not "not floodable".
    flood_hazard_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    # #469 — quanto la cella sta sopra il fondo valle (quota meno la minima
    # entro ~3 km). NULL = DTM assente: ignoto, e il blocco `terrain` del
    # motore alluvione non la usa.
    quota_sul_fondo_m: float | None = Field(default=None, ge=0.0)
    # Fase 3a (#63) — CLMS Imperviousness Density, frazione di suolo
    # impermeabilizzato. Amplifica il solo ramo pluviale: il cemento non fa
    # crescere un fiume, fa scorrere la stessa pioggia invece di lasciarla
    # infiltrare. NULL = ignoto, che non è 0 (= suolo tutto permeabile).
    imperviousness_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    # #420 — HRL WaterWetness 2018, quota di acqua e umido temporanei nella
    # cella. Modula la suscettibilità delle sole celle mappate. NULL = ignoto.
    water_wetness_temp: float | None = Field(default=None, ge=0.0, le=1.0)
    # #243 — quantile climatologico della cumulata di pioggia al nodo della
    # cella (`limen clima-pioggia`): il metro dell'innesco `cumulata`. NULL =
    # nessun riferimento, e l'innesco resta su Caine.
    pioggia_riferimento_mm: float | None = Field(default=None, gt=0.0)
    # #712 — lo stesso quantile per le durate lunghe di `cumulata.durate_lunghe`
    # (ore → mm). Una durata assente non apre né chiude il cancello.
    pioggia_riferimento_lunghe_mm: dict[int, float] = Field(default_factory=dict)
    # Dal `cell_insar_features` (EGMS), non da `cell_static_factors`: il motore
    # V1 non le legge, lo sfidante ML sì, e finché il bundle non le portava le
    # imparava sui valori veri e le riceveva a zero (#568). NULL = nessun
    # pixel nella cella: lo sfidante lo legge come non misurato (#698).
    # #28 — Copernicus HRL Tree Cover Density, share of the cell under tree
    # canopy (0-1). Not in S: a predictor for a susceptibility model still to
    # be validated. NULL = unknown, which is not 0 (= no trees).
    tree_cover_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    # #28 — the class of the ISPRA 1:100,000 lithology (the legend of
    # `idrogeo:idrogeo_litologia_100k`, `static_layers.LITHOLOGY_CLASSES`).
    # Not in S, and no `litho_weight` is derived from it here. NULL = unknown.
    lithology_class: str | None = None
    # #28 — the layer and edition each static value was read from, by field
    # name (`slope_deg`, `twi`, `lithology_class`, `imperviousness_norm`,
    # `tree_cover_norm`, ...). A field without an entry: source not recorded.
    layer_sources: dict[str, LayerSource] = Field(default_factory=dict)
    insar_velocity_mmy: float | None = None
    insar_accel_mmy2: float | None = None
    insar_scatterer_count: int | None = Field(default=None, ge=0)
    velocita_verticale_mmy: float | None = None
    velocita_est_mmy: float | None = None
    stagionalita_verticale_mm: float | None = None
    # Con segno, sugli stessi pixel della velocità (#700).
    accelerazione_verticale_mmy2: float | None = None
    accelerazione_verticale_p10_mmy2: float | None = None
    velocita_verticale_p10_mmy: float | None = None


#: Which rain an hour is (#25). The first three are the rains
#: rainfall-thresholds fits its lines on (``rainfall_thresholds.Rain``): rain
#: gauges, the DPC radar alone (IT-DPC-SRI), the DPC «Merging» (radar and
#: gauges). ``model`` is a weather model, analysis or forecast (Open-Meteo,
#: ICON-2I).
RainKind = Literal["gauges", "radar_sri", "merging", "model"]

#: The rains that are measured, not modelled: none can be after the
#: valuation time.
OBSERVED_RAINS: tuple[RainKind, ...] = ("gauges", "radar_sri", "merging")

#: The rains the landslide trigger reads against a line of their own (#25):
#: a series with one of them is split by rain. Gauges and model rain are
#: read, as before, against the Caine curve of the calibration.
RADAR_RAINS: tuple[RainKind, ...] = ("radar_sri", "merging")


class RainfallSample(_Frozen):
    """One hourly rainfall observation (mm).

    ``precipitation_mm`` is ``None`` when the hour was **not measured** (a
    missing radar frame, a station that did not report): not measured is not
    dry (#19). The event reconstruction keeps such an hour inside the event,
    as rainfall-thresholds does, and the event then says its total is a lower
    bound.

    ``rain`` says which rain the hour is (#25). ``None`` is not said, and
    reads as before: model rain against the Caine curve of the calibration.
    """

    timestamp: datetime
    precipitation_mm: float | None = Field(..., ge=0.0)
    rain: RainKind | None = None


class RainfallSeries(_Frozen):
    """Hourly precipitation time-series used by Caine + API computations."""

    samples: tuple[RainfallSample, ...] = ()

    @property
    def total_mm(self) -> float:
        """The rain measured: the hours not measured add nothing (a lower bound)."""
        return float(
            sum(s.precipitation_mm for s in self.samples if s.precipitation_mm is not None)
        )

    @property
    def measured(self) -> bool:
        """Whether at least one hour was measured: an empty series is a rain not read."""
        return any(s.precipitation_mm is not None for s in self.samples)

    @property
    def unmeasured_hours(self) -> int:
        """The hours in the series that were not measured."""
        return sum(1 for s in self.samples if s.precipitation_mm is None)

    @property
    def rains(self) -> frozenset[RainKind]:
        """The rains of the series (#25); an hour not labelled counts as ``model``."""
        return frozenset(s.rain or "model" for s in self.samples)


class SeismicHistoryEvent(_Frozen):
    """One past seismic event relevant to a cell (within the lookback window)."""

    event_id: str
    origin_time: datetime
    magnitude: float = Field(..., gt=0.0)
    distance_km: float = Field(..., ge=0.0)
    pga_g: float = Field(..., ge=0.0, description="Local PGA in units of g")
    #: How far to believe ``pga_g`` (#27), from ``ingv_shakemap`` (``trust_at``,
    #: ``sample_pga``, ``estimate_pga``): the standard deviation of ln PGA
    #: (``STDPGA``), the map's status (``automatic`` until reviewed), and
    #: ``estimated`` when no map exists and the PGA is a model's. ``None``:
    #: not known, and the PGA counts as before.
    sigma_ln_pga: float | None = Field(default=None, ge=0.0)
    map_status: str | None = None
    estimated: bool = False


class DynamicInputs(_Frozen):
    """Time-varying inputs needed by M / E / F components."""

    valuation_time: datetime
    rainfall: RainfallSeries = RainfallSeries()
    api_30_mm: float | None = Field(default=None, ge=0.0)
    api_baseline_mm: float | None = Field(default=None, ge=0.0)
    #: La σ della pioggia a 30 giorni del nodo nel mese (#357), con
    #: ``api_baseline_mm`` la sua media. ``None`` ⇒ la σ nazionale.
    api_sigma_mm: float | None = Field(default=None, ge=0.0)
    soil_moisture_0_7: float | None = Field(default=None, ge=0.0, le=1.0)
    # Standing snowpack depth over the window (m) — drives the rain-on-snow
    # amplification of M. AOI-level in V1 (like soil moisture).
    snow_depth_m: float | None = Field(default=None, ge=0.0)
    # Issue #8 — dynamic flood signals (opt-in feed). All None ⇒ flood bonus 0.
    # pluvial: forecast cumulated rain over the next 72 h (mm).
    flood_forecast_rain_72h_mm: float | None = Field(default=None, ge=0.0)
    # fluvial: forecast peak river discharge / seasonal normal (Open-Meteo Flood).
    river_discharge_ratio: float | None = Field(default=None, ge=0.0)
    #: La distribuzione locale delle piogge a 72 ore del nodo della cella
    #: (quantili ai livelli di `core/scoring/flood/climatologia.py`), per le
    #: soglie locali degli allagamenti. ``None`` ⇒ soglie nazionali.
    flood_rain_quantiles: tuple[float, ...] | None = None
    #: Alluvione (#199): la pioggia già caduta sulla cella secondo il radar
    #: DPC, e la prevista sulle sole ore della finestra che restano dopo
    #: quelle osservate. Le frane non le leggono.
    flood_rain_observed_mm: float | None = Field(default=None, ge=0.0)
    #: Ogni quanti anni capita lì l'osservata (#643); None = spento o non si sa.
    flood_rain_observed_years: float | None = Field(default=None, ge=1.0)
    #: La pioggia dei prossimi minuti dal nowcast radar, mm (#643).
    flood_rain_ahead_mm: float | None = Field(default=None, ge=0.0)
    flood_rain_head_mm: float | None = Field(default=None, ge=0.0)
    # coastal: normalised sea surge / wave signal in [0,1] (Open-Meteo Marine).
    coastal_surge_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    seismic_history: tuple[SeismicHistoryEvent, ...] = ()
    months_since_fire: float | None = Field(default=None, ge=0.0)
    #: Severità del bruciato in [0,1] (#67), dalla densità di FRP FIRMS.
    #: `None` = non misurata, che il motore legge come "nessuna
    #: modulazione" e non come "bruciato debolmente".
    fire_severity: float | None = Field(default=None, ge=0.0, le=1.0)
    # Fase 2a (#61) — i sei numeri della catena FWI per questa cella, già
    # avanzati al giorno di valutazione dallo step FwiUpdate. Assente sulle
    # celle senza stato ricorsivo: il motore incendio lo dichiara invece di
    # inventare un indice da uno stato che non c'è.
    fire_weather: FireWeatherState | None = None
    #: Il FWI che vale 1 nel nodo della cella (#476); None = ``normalisation_max``.
    fwi_normalisation_max: float | None = Field(default=None, gt=0.0)
    # V1.5 — per-cell in-situ aggregate. Absent on cells without sensors;
    # the engine then runs the pure V1 path for that cell.
    sensor_features: SensorFeatures | None = None
    #: The GloFAS evidence of the node's river (#26), from
    #: :func:`limen_core.flood.fluvial_evidence`: the share of the ensemble
    #: members at the level the peak reaches, the runs in a row that forecast
    #: it, and the size of the river (``glofas_ewds.trust(...).size``). Read
    #: only by the flood engine's ``fluvial.ensemble`` and
    #: ``fluvial.small_rivers`` blocks. ``None`` = not read.
    river_members_share: float | None = Field(default=None, ge=0.0, le=1.0)
    river_runs_in_a_row: int | None = Field(default=None, ge=0)
    river_size: Literal["large", "medium", "small", "none"] | None = None

    @model_validator(mode="after")
    def _observed_rain_not_after_valuation(self) -> DynamicInputs:
        # #25: nothing measures the future. An observed hour after the
        # valuation time is a wrong label (a forecast is `model`).
        late = [
            s.timestamp
            for s in self.rainfall.samples
            if s.rain in OBSERVED_RAINS and s.timestamp > self.valuation_time
        ]
        if late:
            raise ValueError(
                f"rain labelled as observed after the valuation time {self.valuation_time}: "
                f"{late[0]} (a forecast is rain='model')"
            )
        return self


class IffiInventario(_Frozen):
    """How far the IFFI inventory can be trusted where the cell is (#22).

    From ``ispra_idrogeo.reliability`` for the municipality of the cell
    (``limen_core.iffi.IffiReliability.per_bundle()``): ``rispetto_italia`` is
    the IFFI landslides per km² of land in landslide hazard P3+P4, as a share
    of Italy's figure, the municipality is judged by (its province's);
    ``None`` under 1 km² of hazard land, not measured. ``scarso`` is
    ``Reliability.thin``: a low IFFI density there may mean little surveyed.
    """

    rispetto_italia: float | None = Field(default=None, ge=0.0)
    scarso: bool = False

    @property
    def inventario_scarso(self) -> bool:
        """``scarso`` under the name ``limen_core.backtest.iffi_stratum`` reads."""
        return self.scarso


#: The IFFI strata of :attr:`StaticBreakdown.iffi_strato` (#22), those of
#: ``limen_core.backtest.iffi_stratum``: the inventory is thin there, or not.
IffiStrato = Literal["thin", "surveyed"]


class CellFeatureBundle(_Frozen):
    """Engine input — everything needed to score one cell at one moment."""

    aoi_id: str
    cell_id: str
    static: StaticFactors
    dynamic: DynamicInputs
    # `None` = deducila dall'AOI (la mappa sta nello YAML). Era una stringa
    # col default "italy_default", e nessuno dei quattro punti che la
    # impostano la impostava davvero: tutta l'Italia girava sulla curva
    # generica e tre tarature su quattro erano configurazione morta (#122).
    # Col default vuoto il motore risolve da sé, e chi vuole una curva
    # precisa — un test, un confronto — la dichiara.
    macroregion: str | None = None
    #: #22: the IFFI reliability of the cell's municipality. ``None`` = not
    #: carried: the IFFI term is as before and has no stratum.
    iffi_inventario: IffiInventario | None = None

    @model_validator(mode="after")
    def _cell_id_consistency(self) -> CellFeatureBundle:
        if self.static.cell_id != self.cell_id:
            raise ValueError(
                f"CellFeatureBundle.cell_id ({self.cell_id!r}) "
                f"differs from static.cell_id ({self.static.cell_id!r})"
            )
        return self


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
#: The static terms of the landslide engine, by the name ``StaticBreakdown`` gives them.
STATIC_TERMS: tuple[str, ...] = ("susc_ispra", "iffi_density", "slope", "pai", "litho_weight")

#: The static layers a susceptibility model reads (#28), by the name
#: ``StaticBreakdown.strati_ignoti`` gives them, with the ``StaticFactors``
#: field each one fills. Only ``slope`` is also a term of S: the others are
#: read, reported and not scored until a model is validated on held-out areas.
STATIC_LAYERS: dict[str, str] = {
    "slope": "slope_deg",
    "twi": "twi",
    "lithology_class": "lithology_class",
    "imperviousness": "imperviousness_norm",
    "tree_cover": "tree_cover_norm",
}

#: The day's landslide inputs, by the id :meth:`ComponentBreakdown.segnali` gives them.
LANDSLIDE_SIGNALS: tuple[str, ...] = ("pioggia", "api", "umidita_suolo")

#: The landslide fallbacks, by the id :meth:`ComponentBreakdown.segnali` gives them
#: (#21). Like every signal, ``True`` is the real thing and ``False`` the
#: fallback: ``soglia_regionale`` False is the national curve (``italy_default``)
#: for an AOI without a macroregion, ``pai`` False a cell without a PAI class
#: (its term counts 0), ``pericolo_idraulico`` False a cell without the ISPRA
#: flood hazard class (H counts 0).
LANDSLIDE_FALLBACKS: tuple[str, ...] = ("soglia_regionale", "pai", "pericolo_idraulico")

#: Where the PGA that makes E comes from (#27), by the id
#: :meth:`ComponentBreakdown.segnali` gives them. Present only when E > 0 and
#: the deciding earthquake says where its PGA comes from (absent otherwise,
#: so a row of before reads the same): ``mappa_rivista`` True for a reviewed
#: ShakeMap, False for an automatic one; ``pga_da_mappa`` False for a PGA
#: estimated by a model with no map. Each lowers ``affidabilita()`` with the
#: fallbacks.
SEISMIC_SIGNALS: tuple[str, ...] = ("mappa_rivista", "pga_da_mappa")


class StaticBreakdown(_Frozen):
    susc_ispra: float = Field(..., ge=0.0, le=1.0)
    iffi_density: float = Field(..., ge=0.0, le=1.0)
    slope: float = Field(..., ge=0.0, le=1.0)
    pai: float = Field(..., ge=0.0, le=1.0)
    litho_weight: float = Field(..., ge=0.0, le=1.0)
    #: The terms whose input the cell does not have (#19), by name in
    #: :data:`STATIC_TERMS`. Their number above is still 0, as it was, so the
    #: score does not move; this says that the 0 is "unknown", not "measured
    #: low". ``None`` = not recorded (rows written before), ``()`` = all known.
    ignoti: tuple[str, ...] | None = None
    #: The static layers the cell does not have (#28), by name in
    #: :data:`STATIC_LAYERS`. They do not enter S (``slope`` aside, which
    #: ``ignoti`` already holds) nor the reliability: this says what a
    #: susceptibility model would be missing. ``None`` = not recorded.
    strati_ignoti: tuple[str, ...] | None = None
    #: #22: the IFFI stratum of the cell, for a backtest that reports the
    #: cells where IFFI is thin apart. ``None`` = the bundle did not carry the
    #: IFFI reliability.
    iffi_strato: IffiStrato | None = None
    #: #22: what the IFFI density was divided by (``static.iffi_affidabilita``),
    #: in (0, 1]; ``None`` when it was not (option off, reliability unknown).
    iffi_correzione: float | None = Field(default=None, gt=0.0, le=1.0)


class EventoPioggia(_Frozen):
    """L'evento di pioggia che la curva di Caine ha guardato, con le sue unità.

    Serve a chi racconta il punteggio (#678): «145 mm in 7 ore contro una
    soglia di 2,4 mm/h» invece di «soglia superata sì/no». Non entra nel
    punteggio, che legge ``caine_excess``.
    """

    durata_h: float = Field(..., gt=0.0)
    cumulata_mm: float = Field(..., ge=0.0)
    intensita_mm_h: float = Field(..., ge=0.0)
    soglia_mm_h: float = Field(..., ge=0.0)
    #: Hours inside the event that were not measured (#19): ``cumulata_mm``
    #: is then what was measured, a lower bound.
    ore_non_misurate: int = Field(default=0, ge=0)
    #: An hour within the dry break before or after the event was not
    #: measured: the event may have begun earlier or not be over.
    bordi_non_misurati: bool = False

    @property
    def al_minimo(self) -> bool:
        """``True`` when the rain of the event is a lower bound of the real one.

        rainfall-thresholds' ``EventAssessment.at_least``, with the borders
        read only where the series says ``None``: an hour outside the series
        is outside the window the engine was given, not a gap in it.
        """
        return self.ore_non_misurate > 0 or self.bordi_non_misurati


class InnescoPioggia(_Frozen):
    """One rain of the series against the line of that rain (#25).

    When the series carries radar or Merging hours the trigger reads each
    rain apart: for one rain, the hours of the others are not measured. The
    line is the Caine curve of the calibration for gauges and model rain
    (``soglia_fonte="caine"``), the line rainfall-thresholds fitted on that
    rain otherwise (``"rainfall-thresholds"``, ``choose_threshold``).
    ``soglia_alpha`` is the line as used: lowered by a recent earthquake and,
    where no line was fitted on that rain, scaled by ``radar_gauge_factor``.
    """

    pioggia: RainKind
    caine_excess: float = Field(..., ge=0.0)
    soglia_alpha: float = Field(..., gt=0.0)
    soglia_beta: float
    soglia_fonte: Literal["caine", "rainfall-thresholds"]
    #: The area of the line: a macroregion of the calibration, or the area
    #: rainfall-thresholds resolved (a region, a macroregion, ``italy``).
    area: str
    #: Whether the line was fitted on this rain in this area; ``None`` for the
    #: Caine curve of the calibration, which does not say.
    soglia_tarata: bool | None = None
    #: The scale applied to a line fitted on another rain (1 = none).
    radar_gauge_factor: float = Field(default=1.0, gt=0.0)
    #: rainfall-thresholds' reasons when the line is not calibrated there.
    motivi: tuple[str, ...] = ()
    evento_pioggia: EventoPioggia | None = None


class MeteoBreakdown(_Frozen):
    caine_excess: float = Field(..., ge=0.0)
    caine_norm: float = Field(..., ge=0.0, le=1.0)
    api_factor: float = Field(..., ge=0.0, le=1.0)
    soil_factor: float = Field(..., ge=0.0, le=1.0)
    # Rain-on-snow amplification (0 when no snowpack / no snow block).
    snow_factor: float = Field(default=0.0, ge=0.0, le=1.0)
    # #243: l'innesco dalla cumulata relativa al nodo; None quando non è attivo.
    cumulata_norm: float | None = Field(default=None, ge=0.0, le=1.0)
    # #441: di quanto è scesa la soglia di pioggia per i terremoti recenti.
    riduzione_sismica: float = Field(default=0.0, ge=0.0, lt=1.0)
    # #678: l'evento confrontato con la curva; None senza pioggia nella finestra.
    evento_pioggia: EventoPioggia | None = None
    # V1.5: which inputs came from in-situ sensors (vs Open-Meteo).
    # Empty tuple on the pure V1 path.
    measured_overrides: tuple[str, ...] = ()
    #: Which of the day's inputs arrived, by id in :data:`LANDSLIDE_SIGNALS`
    #: (#19), and which fallbacks were not needed, by id in
    #: :data:`LANDSLIDE_FALLBACKS` (#21; ``pai`` excepted, which
    #: ``StaticBreakdown.ignoti`` already holds). A missing rain series leaves
    #: ``caine_norm`` at 0, a missing API or soil moisture leaves its factor at
    #: the neutral 0.5: the numbers do not change, this says they are
    #: placeholders. ``None`` = not recorded (rows written before), which
    #: reads as "no signals", not as "missing".
    segnali: dict[str, bool] | None = None
    #: #25: each rain of the series against its own line, when the series
    #: has radar or Merging hours; ``caine_excess`` and ``evento_pioggia``
    #: above are then those of the rain furthest above its line. ``None`` =
    #: one rain, read as before.
    per_pioggia: tuple[InnescoPioggia, ...] | None = None


class KinematicBreakdown(_Frozen):
    """Sub-terms for the V1.5 K component (zero when no sensor coverage)."""

    velocity_mmd: float | None = None
    acceleration_mmd2: float | None = None
    inverse_velocity: float | None = None
    velocity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    acceleration_score: float = Field(default=0.0, ge=0.0, le=1.0)
    hard_escalation: bool = False


class FireWeatherState(_Frozen):
    """La catena FWI di una cella in un giorno (Van Wagner 1987).

    Input del motore incendio, non output: i tre codici ricorsivi vivono in
    `fwi_state` e attraversano i riavvii, e questa è la loro lettura del
    giorno insieme ai tre indici derivati.
    """

    day: date
    ffmc: float = Field(..., ge=0.0, le=101.0)
    dmc: float = Field(..., ge=0.0)
    dc: float = Field(..., ge=0.0)
    isi: float = Field(..., ge=0.0)
    bui: float = Field(..., ge=0.0)
    fwi: float = Field(..., ge=0.0)
    #: Giorni consecutivi di catena alle spalle. Sotto lo spin-up i codici
    #: non sono ancora significativi e il motore lo segnala.
    chain_days: int = Field(default=0, ge=0)


class HazardBreakdown(_Frozen):
    """Base of every per-hazard breakdown.

    Carries the discriminator plus three **projections**. Component *names*
    are hazard-specific by definition -- S/M/E/F/H/K describe how a slope
    fails and mean nothing for a wildfire -- so the base holds no components
    of its own; instead it declares the three questions every consumer that
    must work for any hazard actually asks. Each subclass answers them in its
    own terms, and no consumer grows a branch per danger.
    """

    hazard_type: HazardType

    def components(self) -> dict[str, float]:
        """Named drivers, for a narrative or a generic breakdown view.

        Labels are the hazard's own: the briefing quotes the top three and
        must not have to know which danger it is describing.
        """
        return {}

    def factors_payload(self) -> dict[str, Any]:
        """What goes into ``risk_assessments.factors``.

        Owned here rather than by the persistence executor so the stored
        shape follows the breakdown that produced it. The landslide payload
        is byte-identical to the one written before this method existed --
        rows and the ``/api/cell/{id}/breakdown`` reader are untouched.
        """
        return self.model_dump(mode="json")

    def predisposition(self) -> float:
        """Static susceptibility in [0, 1] -- terrain, not weather.

        The alert gate uses it to keep below-High alerts to cells that are
        actually predisposed ("moderate rain on a susceptible slope", not
        "moderate rain anywhere"). Every hazard has such a notion; which
        component carries it is the subclass's business.
        """
        return 0.0

    def measured(self) -> bool:
        """Whether the dynamic input this hazard needs actually arrived.

        A degraded source gives a neutral result, and for a multiplicative
        engine the neutral result is **zero** -- indistinguishable, once it
        reaches a map, from a genuinely calm cell (#143). Only the breakdown
        knows the difference, because only the breakdown holds the raw
        signal, so it is the breakdown that answers.

        The default is ``True``: a hazard whose score stands on terrain alone
        is measured even when the weather is missing. The ones that need a
        live feed say so themselves.
        """
        return True

    def segnali(self) -> dict[str, bool]:
        """Which of the day's input signals arrived, by id (#484).

        The finer-grained sibling of :meth:`measured`: «rain yes, river no»
        is measured, but on half of what the engine can read. Static inputs
        are not here -- whether a layer is loaded is a property of the cell,
        not of the run, and ``core/dati_di_base.py`` already says it. The
        default is no signals; the landslide breakdown records its own
        since #19 (rows written before have none).
        """
        return {}

    def affidabilita(self) -> Reliability | None:
        """How far to trust the score, as a ``limen_common.Reliability`` (#19).

        The score is the share of :meth:`segnali` that arrived, the reasons
        name the ones that did not; not measured when :meth:`measured` is
        false. ``None`` when the breakdown records no signals (a row written
        before they were recorded): "not known" is not "fully trusted".
        """
        segnali = self.segnali()
        if not segnali:
            return None
        mancanti = tuple(f"{nome} non arrivato" for nome, ok in segnali.items() if not ok)
        if not self.measured():
            return Reliability.not_measured(*mancanti)
        return Reliability.of(sum(segnali.values()) / len(segnali), *mancanti)

    @classmethod
    def from_factors(cls, payload: dict[str, Any]) -> Self:
        """Rebuild from a persisted ``factors`` blob.

        The inverse of :meth:`factors_payload`. It exists as a method, not as
        a plain ``model_validate`` at the call site, because JSONB does not
        round-trip Python types: these models are ``strict=True``, so a date
        comes back as a string and is refused. Each subclass restores what its
        own payload lost.
        """
        discriminator = cls.model_fields["hazard_type"].default
        return cls.model_validate({**payload, "hazard_type": discriminator})


class ComponentBreakdown(HazardBreakdown):
    """Landslide components + their normalised inputs, for auditability.

    V1 ships five components (S/M/E/F/H, ``k`` always 0). V1.5 activates
    K on monitored cells and renormalises the others — but the same DTO
    shape carries both regimes so downstream consumers (ChatAgents,
    persistence, frontend) stay backwards-compatible.

    The name is kept from before the hazard dimension existed: renaming it
    would touch every scoring consumer for no gain. Fase 2 adds
    ``FloodBreakdown`` and ``WildfireBreakdown`` alongside it.
    """

    hazard_type: Literal[HazardType.LANDSLIDE] = HazardType.LANDSLIDE

    s: float = Field(..., ge=0.0, le=1.0)
    m: float = Field(..., ge=0.0, le=1.0)
    e: float = Field(..., ge=0.0, le=1.0)
    f: float = Field(..., ge=0.0, le=1.0)
    h: float = Field(..., ge=0.0, le=1.0)
    k: float = Field(default=0.0, ge=0.0, le=1.0)

    static_terms: StaticBreakdown
    meteo_terms: MeteoBreakdown
    kinematic_terms: KinematicBreakdown | None = None

    #: Di quanto la severità del bruciato ha attenuato il fattore F (#67).
    #: 1.0 = nessuna attenuazione, che è anche il caso "severità non
    #: misurata". Deliberatamente **fuori** da `factors_payload()`: quel
    #: dizionario deve restare identico byte per byte alla forma pre-Fase-2,
    #: altrimenti ogni riga già scritta in `risk_assessments` cambierebbe
    #: forma e il lettore dell'endpoint breakdown si romperebbe. Qui serve
    #: all'API e alla narrativa, non alla persistenza.
    fire_severity_multiplier: float = Field(default=1.0, ge=0.0, le=1.0)
    fire_severity: float | None = Field(default=None, ge=0.0, le=1.0)

    def components(self) -> dict[str, float]:
        return {"S": self.s, "M": self.m, "E": self.e, "F": self.f, "H": self.h, "K": self.k}

    def factors_payload(self) -> dict[str, Any]:
        # Exactly the keys `PersistResultExecutor` wrote before the projection
        # existed: changing them would silently reshape every stored row and
        # break the breakdown endpoint's reader.
        return {
            "s": self.s,
            "m": self.m,
            "e": self.e,
            "f": self.f,
            "h": self.h,
            # Senza `ignoti` registrati (#19), né lo strato IFFI (#22), le
            # chiavi restano quelle di prima.
            "static_terms": self.static_terms.model_dump(
                exclude={
                    campo
                    for campo in ("ignoti", "strati_ignoti", "iffi_strato", "iffi_correzione")
                    if getattr(self.static_terms, campo) is None
                }
            ),
            # Senza l'innesco `cumulata` le chiavi restano quelle di prima;
            # lo stesso per i `segnali` (#19), che le righe nuove portano.
            "meteo_terms": self.meteo_terms.model_dump(
                exclude={
                    campo
                    for campo in ("cumulata_norm", "evento_pioggia", "segnali", "per_pioggia")
                    if getattr(self.meteo_terms, campo) is None
                }
            ),
        }

    def predisposition(self) -> float:
        return self.s

    def measured(self) -> bool:
        # The rain is the trigger: without it ``caine_norm`` is 0 and the
        # score is the terrain's alone, which on a map reads as "dry day".
        # API and soil moisture missing lower the reliability but do not make
        # the score unmeasured. A row that did not record its signals is
        # measured: retro-marking it would be inventing in reverse (#143).
        segnali = self.meteo_terms.segnali
        return True if segnali is None else segnali.get("pioggia", True)

    def segnali(self) -> dict[str, bool]:
        if self.meteo_terms.segnali is None:
            return {}
        segnali = dict(self.meteo_terms.segnali)
        if self.static_terms.ignoti is not None:
            segnali["pai"] = "pai" not in self.static_terms.ignoti
        return segnali

    def affidabilita(self) -> Reliability | None:
        """The day's signals, the static terms and the fallbacks, joined with ``weakest``.

        Three parts: the dynamic one (not measured without rain; otherwise the
        share of :data:`LANDSLIDE_SIGNALS` that arrived), the static one (the
        share of :data:`STATIC_TERMS` the cell has; a PAI missing is said
        here) and the fallbacks (the share of ``soglia_regionale`` and
        ``pericolo_idraulico`` that were not needed, #21). A rain event whose
        total is a lower bound keeps its score and says so in the reasons.
        """
        tutti = self.segnali()
        segnali = {n: ok for n, ok in tutti.items() if n in LANDSLIDE_SIGNALS}
        ripieghi = {n: ok for n, ok in tutti.items() if n in _RIPIEGHI_NON_STATICI}
        ignoti = self.static_terms.ignoti
        if not segnali and ignoti is None:
            return None
        parti: list[Reliability] = []
        if segnali:
            motivi = [_MOTIVI_SEGNALE[n] for n, ok in segnali.items() if not ok]
            evento = self.meteo_terms.evento_pioggia
            if evento is not None and evento.al_minimo:
                motivi.append(
                    f"evento di pioggia con {evento.ore_non_misurate} ore non misurate"
                    + (" e bordi non misurati" if evento.bordi_non_misurati else "")
                    + ": la cumulata è un minimo"
                )
            # #25: a line not fitted on that rain there is said, not hidden.
            motivi.extend(
                f"soglia della pioggia {p.pioggia} non tarata su quella pioggia in {p.area}"
                for p in self.meteo_terms.per_pioggia or ()
                if p.soglia_tarata is False
            )
            if self.measured():
                parti.append(Reliability.of(sum(segnali.values()) / len(segnali), *motivi))
            else:
                parti.append(Reliability.not_measured(*motivi))
        if ignoti is not None:
            parti.append(
                Reliability.of(
                    1.0 - len(ignoti) / len(STATIC_TERMS),
                    *(
                        _MOTIVI_SEGNALE["pai"] if t == "pai" else f"{t} ignoto: contato 0"
                        for t in ignoti
                    ),
                    # #22: said, not scored: the share stays that of the terms.
                    *(
                        (
                            "inventario IFFI scarso qui: la densità IFFI può dire "
                            "«poco rilevato», non «stabile»",
                        )
                        if self.static_terms.iffi_strato == "thin"
                        else ()
                    ),
                )
            )
        if ripieghi:
            parti.append(
                Reliability.of(
                    sum(ripieghi.values()) / len(ripieghi),
                    *(_MOTIVI_SEGNALE[n] for n, ok in ripieghi.items() if not ok),
                )
            )
        return weakest(*parti)

    @classmethod
    def from_factors(cls, payload: dict[str, Any]) -> Self:
        # JSONB turns tuples into lists, and the model is strict.
        raw = dict(payload)
        meteo = raw.get("meteo_terms")
        if isinstance(meteo, dict) and isinstance(meteo.get("measured_overrides"), list):
            meteo = {**meteo, "measured_overrides": tuple(meteo["measured_overrides"])}
            raw["meteo_terms"] = meteo
        if isinstance(meteo, dict) and isinstance(meteo.get("per_pioggia"), list):
            raw["meteo_terms"] = {
                **meteo,
                "per_pioggia": tuple(
                    {**p, "motivi": tuple(p["motivi"])}
                    if isinstance(p, dict) and isinstance(p.get("motivi"), list)
                    else p
                    for p in meteo["per_pioggia"]
                ),
            }
        static = raw.get("static_terms")
        if isinstance(static, dict):
            raw["static_terms"] = {
                **static,
                **{
                    campo: tuple(static[campo])
                    for campo in ("ignoti", "strati_ignoti")
                    if isinstance(static.get(campo), list)
                },
            }
        return super().from_factors(raw)


#: The fallbacks that are not a static term: ``pai`` is one, and is said there.
_RIPIEGHI_NON_STATICI: tuple[str, ...] = (
    "soglia_regionale",
    "pericolo_idraulico",
    *SEISMIC_SIGNALS,
)

#: Why a missing landslide signal matters, in words a person can check.
_MOTIVI_SEGNALE: dict[str, str] = {
    "pioggia": "pioggia non misurata: l'innesco vale 0",
    "api": "pioggia antecedente (API) non misurata: fattore neutro 0,5",
    "umidita_suolo": "umidità del suolo non misurata: fattore neutro 0,5",
    "soglia_regionale": "soglia nazionale: l'AOI non ha una curva regionale",
    "pai": "PAI assente: il termine PAI vale 0",
    "pericolo_idraulico": "pericolo idraulico sconosciuto: H vale 0",
    "mappa_rivista": "ShakeMap automatica, non ancora rivista: la PGA di E può cambiare",
    "pga_da_mappa": "nessuna ShakeMap: la PGA di E è una stima del modello (GMPE)",
}


class WildfireBreakdown(HazardBreakdown):
    """Componenti del pericolo incendio (#61).

    Nessuna sovrapposizione con `ComponentBreakdown`: `fwi` è meteo del
    giorno, `fuel` è copertura del suolo, `slope` è morfologia. Chiamarli
    S/M/E sarebbe una coincidenza di lettere, non di significato.
    """

    hazard_type: Literal[HazardType.WILDFIRE] = HazardType.WILDFIRE

    fwi_norm: float = Field(..., ge=0.0, le=1.0)
    fuel: float = Field(..., ge=0.0, le=1.0)
    slope: float = Field(..., ge=0.0, le=1.0)

    #: La catena grezza, per verificabilità: un operatore che contesta un
    #: punteggio deve poter risalire ai sei numeri di Van Wagner.
    fire_weather: FireWeatherState | None = None
    #: Il FWI pieno usato per questa cella, quando è quello del nodo (#476).
    fwi_normalisation_max: float | None = None
    #: Vero quando la catena non ha ancora abbastanza giorni alle spalle,
    #: o non c'è affatto. Il punteggio esiste comunque, ma va letto sapendolo.
    spinup: bool = False

    def components(self) -> dict[str, float]:
        return {"FWI": self.fwi_norm, "Combustibile": self.fuel, "Pendenza": self.slope}

    def factors_payload(self) -> dict[str, Any]:
        return {
            "fwi_norm": self.fwi_norm,
            "fuel": self.fuel,
            "slope": self.slope,
            "spinup": self.spinup,
            "fire_weather": (
                self.fire_weather.model_dump(mode="json") if self.fire_weather is not None else None
            ),
            # Solo quando c'è (#476): senza il tetto per nodo le righe restano
            # quelle di prima.
            **(
                {"fwi_normalisation_max": self.fwi_normalisation_max}
                if self.fwi_normalisation_max is not None
                else {}
            ),
        }

    def predisposition(self) -> float:
        # Il combustibile è ciò che una cella *è*, indipendentemente dal
        # tempo del giorno: è l'analogo della suscettibilità di un versante.
        return self.fuel

    def measured(self) -> bool:
        # Senza catena il termine meteo è *ignoto*, e con una forma
        # moltiplicativa questo porta il punteggio a zero — un "nessun
        # pericolo" che nessuno ha misurato. `spinup` non basta a
        # distinguerlo: è vero anche per una catena corta ma reale.
        return self.fire_weather is not None

    def segnali(self) -> dict[str, bool]:
        return {"fwi": self.fire_weather is not None}

    @classmethod
    def from_factors(cls, payload: dict[str, Any]) -> Self:
        # `day` torna da JSONB come stringa, e il modello è strict: senza
        # questa conversione ogni riga incendio farebbe 500 sulla lettura.
        raw = dict(payload)
        fw = raw.get("fire_weather")
        if isinstance(fw, dict) and isinstance(fw.get("day"), str):
            fw = {**fw, "day": date.fromisoformat(fw["day"])}
            raw["fire_weather"] = fw
        return super().from_factors(raw)


class FloodBreakdown(HazardBreakdown):
    """Componenti del pericolo alluvione (#63).

    `susceptibility` è ciò che la cella *è* — dal mosaico idraulico ISPRA —
    e i due trigger sono i due modi in cui l'acqua ci arriva. Tenuti
    distinti, non sommati: sono mitigati da cose diverse, e un operatore
    deve sapere quale dei due sta guardando.
    """

    hazard_type: Literal[HazardType.FLOOD] = HazardType.FLOOD

    susceptibility: float = Field(..., ge=0.0, le=1.0)
    pluvial: float = Field(..., ge=0.0, le=1.0)
    fluvial: float = Field(..., ge=0.0, le=1.0)
    #: La suscettibilità usata dal ramo pluviale (#198): quella ISPRA portata
    #: verso l'alto da cemento e pianura. ``None`` nelle righe di prima, dove
    #: era la stessa di `susceptibility`.
    pluvial_susceptibility: float | None = Field(default=None, ge=0.0, le=1.0)

    #: Falso quando la cella è fuori dalle zone mappate e la suscettibilità
    #: è il valore di ripiego: il punteggio esiste ma poggia su meno.
    mapped: bool = True
    #: I segnali grezzi, per verificabilità.
    discharge_ratio: float | None = None
    #: La pioggia confrontata con la soglia: la prevista sull'intera finestra,
    #: o l'osservata più la prevista sul resto quando è maggiore (#199).
    rain_mm: float | None = None
    #: Vero quando `rain_mm` è un limite inferiore: l'osservata del radar senza
    #: la prevista sul resto della finestra, tenuta perché raggiunge già la
    #: soglia (Limen #713). La pioggia vera è almeno questa.
    rain_lower_bound: bool = False
    #: La cumulata misurata dal radar DPC sulla cella, mm. ``None`` = nessun
    #: fotogramma utilizzabile, non «asciutto».
    rain_observed_mm: float | None = None
    #: Tempo di ritorno dell'osservata e pioggia del nowcast (#643); None = spenti.
    rain_observed_years: float | None = None
    rain_ahead_mm: float | None = None
    #: Le soglie della pioggia usate per questa cella, mm: locali quando il
    #: nodo ha una climatologia (migrazione 065), nazionali altrimenti. Nel
    #: breakdown perché «105 mm, soglia 92» e «105 mm, soglia 40» sono due
    #: letture diverse dello stesso numero.
    rain_threshold_mm: float | None = None
    rain_saturation_mm: float | None = None

    #: Cascata incendio → alluvione (#58). 1.0 = nessuna amplificazione.
    #: Nel breakdown e non solo nel punteggio: un operatore che vede un
    #: rischio pluviale più alto del previsto deve poter risalire al fatto che
    #: quella cella ha bruciato, e a quanti mesi fa.
    post_fire_multiplier: float = Field(default=1.0, ge=1.0)
    months_since_fire: float | None = Field(default=None, ge=0.0)

    #: The GloFAS checks of the fluvial branch (#26), ``None`` when the
    #: ``fluvial.ensemble`` and ``fluvial.small_rivers`` blocks are both off.
    #: The trigger before them, the reasons of :func:`limen_core.flood.hold_back`
    #: acted on, and one signal per block on: ``accordo_ensemble`` (False: the
    #: branch was discounted) and ``fiume_visibile`` (False: a river too small,
    #: or none, so the branch was set to 0 and the pluvial path speaks; or a
    #: size not known).
    fluvial_unweighted: float | None = Field(default=None, ge=0.0, le=1.0)
    fluvial_hold_back: tuple[str, ...] | None = None
    segnali_fiume: dict[str, bool] | None = None

    def components(self) -> dict[str, float]:
        return {
            "Suscettibilità": self.susceptibility,
            "Pioggia": self.pluvial,
            "Fiume": self.fluvial,
        }

    def factors_payload(self) -> dict[str, Any]:
        return {
            "susceptibility": self.susceptibility,
            "pluvial_susceptibility": self.pluvial_susceptibility,
            "pluvial": self.pluvial,
            "fluvial": self.fluvial,
            "mapped": self.mapped,
            "discharge_ratio": self.discharge_ratio,
            "rain_mm": self.rain_mm,
            "rain_observed_mm": self.rain_observed_mm,
            "rain_threshold_mm": self.rain_threshold_mm,
            "rain_saturation_mm": self.rain_saturation_mm,
            "post_fire_multiplier": self.post_fire_multiplier,
            "months_since_fire": self.months_since_fire,
            # Solo quando ci sono (#643): spenti gli usi del radar, le righe
            # restano identiche a prima, e un'immagine precedente le rilegge.
            **{
                k: v
                for k, v in (
                    ("rain_observed_years", self.rain_observed_years),
                    ("rain_ahead_mm", self.rain_ahead_mm),
                    # Limen #713: solo quando la pioggia è un limite inferiore.
                    ("rain_lower_bound", self.rain_lower_bound or None),
                    # #26: only with the GloFAS blocks on.
                    ("fluvial_unweighted", self.fluvial_unweighted),
                    ("fluvial_hold_back", self.fluvial_hold_back),
                    ("segnali_fiume", self.segnali_fiume),
                )
                if v is not None
            },
        }

    def predisposition(self) -> float:
        # La suscettibilità idraulica è ciò che la cella è a prescindere dal
        # tempo: l'analogo della fragilità di un versante.
        return self.susceptibility

    def measured(self) -> bool:
        # I due trigger *sono* il motore: senza nessuno dei due segnali grezzi
        # il punteggio è `suscettibilità per zero`, che è zero ovunque. Basta
        # che ne arrivi uno — «piove ma non so quanto è grosso il fiume» è
        # un'alluvione misurata a metà, non una non misurata.
        return self.rain_mm is not None or self.discharge_ratio is not None

    def segnali(self) -> dict[str, bool]:
        return {
            "pioggia": self.rain_mm is not None,
            "portata": self.discharge_ratio is not None,
            **(self.segnali_fiume or {}),
        }

    def affidabilita(self) -> Reliability | None:
        if not self.segnali_fiume:
            return super().affidabilita()
        segnali = self.segnali()
        mancanti = tuple(
            _MOTIVI_FIUME.get(nome, f"{nome} non arrivato")
            for nome, ok in segnali.items()
            if not ok
        )
        if not self.measured():
            return Reliability.not_measured(*mancanti)
        return Reliability.of(sum(segnali.values()) / len(segnali), *mancanti)

    @classmethod
    def from_factors(cls, payload: dict[str, Any]) -> Self:
        raw = dict(payload)
        if isinstance(raw.get("fluvial_hold_back"), list):
            raw["fluvial_hold_back"] = tuple(raw["fluvial_hold_back"])
        return super().from_factors(raw)


#: Why a GloFAS check of the flood breakdown lowers the reliability (#26).
_MOTIVI_FIUME: dict[str, str] = {
    "accordo_ensemble": "ensemble GloFAS poco concorde o alla prima corsa: ramo fluviale scontato",
    "fiume_visibile": (
        "fiume troppo piccolo per GloFAS, assente o di taglia ignota: vale il ramo pluviale"
    ),
}


#: The concrete breakdowns, discriminated by ``hazard_type``. Pydantic needs
#: the closed union to round-trip a nested breakdown; the base class alone
#: would serialise only the discriminator and drop every number.
AnyHazardBreakdown = Annotated[
    ComponentBreakdown | WildfireBreakdown | FloodBreakdown,
    Field(discriminator="hazard_type"),
]

_BREAKDOWN_BY_HAZARD: dict[HazardType, type[HazardBreakdown]] = {
    HazardType.LANDSLIDE: ComponentBreakdown,
    HazardType.WILDFIRE: WildfireBreakdown,
    HazardType.FLOOD: FloodBreakdown,
}


def breakdown_from_factors(hazard: HazardType, payload: dict[str, Any]) -> HazardBreakdown:
    """Rebuild a breakdown from a persisted ``factors`` blob.

    Dispatches to the hazard's own :meth:`HazardBreakdown.from_factors`, which
    restores whatever JSONB flattened. Callers that read historical rows are
    responsible for supplying defaults for keys a newer pipeline added --
    :mod:`limen.api.endpoints.risk` does that for landslide.
    """
    cls = _BREAKDOWN_BY_HAZARD.get(hazard)
    if cls is None:
        raise ValueError(f"no breakdown class for hazard {hazard.value!r}")
    return cls.from_factors(payload)


def segnali_da_factors(hazard: HazardType, payload: dict[str, Any]) -> dict[str, bool]:
    """:meth:`HazardBreakdown.segnali` of a persisted row (#484).

    A row that does not read back as a breakdown (historical, another shape)
    does not say which signals it had: no signals beats invented ones.
    """
    try:
        return breakdown_from_factors(hazard, payload).segnali()
    except ValueError:
        return {}


#: Covariant because :class:`RiskScore` is frozen: a
#: ``RiskScore[ComponentBreakdown]`` is safely usable wherever a
#: ``RiskScore[HazardBreakdown]`` is expected, which is what lets the engine
#: registry hold engines for different hazards behind one type.
BreakdownT_co = TypeVar("BreakdownT_co", bound=HazardBreakdown, covariant=True)


# UP046 is suppressed below: PEP 695 (`class RiskScore[B: HazardBreakdown]`)
# infers variance instead of declaring it, and mypy infers *invariant* here
# because a Pydantic field reads as a mutable attribute. That breaks the
# assignment this design depends on, RiskScore[ComponentBreakdown] into
# RiskScore[HazardBreakdown], so the explicit covariant TypeVar has to stay.
class RiskScore(_Frozen, Generic[BreakdownT_co]):  # noqa: UP046
    """Engine output, parameterised by the hazard's breakdown shape.

    Generic rather than pinned to :class:`ComponentBreakdown` so the
    landslide engine can return ``RiskScore[ComponentBreakdown]`` and its
    callers keep reading ``.breakdown.s`` with no cast and no narrowing,
    while a flood or wildfire engine returns its own breakdown through the
    same class.
    """

    score: float = Field(..., ge=0.0, le=1.0)
    level: RiskLevel
    breakdown: BreakdownT_co
    model_version: str
    # V1.5 — operator-facing hint that the engine took the in-situ path
    # for this cell (raised confidence + the M' override + K active).
    monitored: bool = False
    # V1.5 — set by the engine when acceleration ≥ alarm. The
    # AlertDispatch executor uses this to bypass the threshold gate.
    hard_escalation: bool = False

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


__all__: Sequence[str] = (
    "LANDSLIDE_FALLBACKS",
    "LANDSLIDE_SIGNALS",
    "OBSERVED_RAINS",
    "RADAR_RAINS",
    "SEISMIC_SIGNALS",
    "STATIC_LAYERS",
    "STATIC_TERMS",
    "AnyHazardBreakdown",
    "BreakdownT_co",
    "CellFeatureBundle",
    "ComponentBreakdown",
    "DynamicInputs",
    "EventoPioggia",
    "FireWeatherState",
    "FloodBreakdown",
    "HazardBreakdown",
    "IffiInventario",
    "IffiStrato",
    "InnescoPioggia",
    "KinematicBreakdown",
    "LayerSource",
    "MeteoBreakdown",
    "RainKind",
    "RainfallSample",
    "RainfallSeries",
    "RiskLevel",
    "RiskScore",
    "SeismicHistoryEvent",
    "SensorFeatures",
    "StaticBreakdown",
    "StaticFactors",
    "WildfireBreakdown",
    "breakdown_from_factors",
    "segnali_da_factors",
)

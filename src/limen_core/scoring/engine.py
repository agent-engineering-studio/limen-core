"""MultiFactorScoringEngine — the V1 deterministic risk engine.

Pure function from :class:`CellFeatureBundle` to :class:`RiskScore`.
No I/O. No LLM. No network. The bundle assembler — fed by the DB, the
caches, and the integration clients — is a separate concern (Phase 4).

The aggregation is the §2.4 weighted linear combination:

    S(c) = w_susc · norm(susc_ISPRA) + w_iffi · norm(iffi_density)
         + w_slope · norm(slope) + w_pai · norm(PAI) + w_litho · litho_weight
    M(c,t) = w_caine · norm(caine_excess) + w_api · api_factor
           + w_soil · soil_factor
    risk = w_S · S + w_M · M + w_E · E + w_F · F + w_H · H

with five-class classification using the cutoffs in
:class:`ClassCutoffs`. ``H`` is the ISPRA Mosaicatura Idraulica flood
class (Phase 12+); cells without a populated ``flood_hazard_norm``
keep the V1 baseline ``H = 0``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import timedelta

from rainfall_thresholds import ISTAT_REGIONS, PowerLawThreshold, RainfallEvent, choose_threshold

from limen_core._numeric import clamp01 as _clamp01
from limen_core.backtest import iffi_stratum
from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    RADAR_RAINS,
    STATIC_LAYERS,
    CellFeatureBundle,
    ComponentBreakdown,
    EventoPioggia,
    IffiStrato,
    InnescoPioggia,
    KinematicBreakdown,
    MeteoBreakdown,
    RainfallSample,
    RainKind,
    RiskScore,
    StaticBreakdown,
)
from limen_core.scoring.api import api_factor
from limen_core.scoring.base import ScoringEngine, classify_score
from limen_core.scoring.caine import (
    bordi_non_misurati,
    caine_excess,
    compute_against,
    compute_caine,
    curva_regionale,
    evento_contro,
    soglia,
)
from limen_core.scoring.flood.engine import FloodScoringEngine
from limen_core.scoring.flood_forecast import flood_engine_bonus, flood_forecast_bonus
from limen_core.scoring.kinematic import compute_kinematic
from limen_core.scoring.post_fire import post_fire_factor, severity_multiplier
from limen_core.scoring.regional_thresholds import (
    CaineBlock,
    CaineMacroregion,
    FloodThresholds,
    RegionalThresholds,
    SnowBlock,
    SoilBlock,
    load_hazard_thresholds,
    load_regional_thresholds,
)
from limen_core.scoring.seismic_decay import (
    compute_seismic,
    fonte_pga,
    riduzione_soglia_pioggia,
    segnali_pga,
)

# How much "log10-excess above Caine threshold" should map to 1.0?
# One full decade above threshold is already extreme — we cap norm() at
# that point. Lives here (and not in the YAML) because it is internal
# normalisation, not a tunable knob; the §2.4 paper allows ≥ 1 here.
_CAINE_LOG_EXCESS_CAP = 1.0

#: The order in which the trigger reads the rains of a series (#25): on a tie
#: the first wins, so a measured rain is named before a modelled one.
_ORDINE_PIOGGE: tuple[RainKind, ...] = ("radar_sri", "merging", "gauges", "model")

#: rainfall-thresholds' area of each macroregion of the calibration.
_AREA_DI_MACROREGIONE: dict[str, str] = {
    "northern_italy": "northern",
    "central_italy": "central",
    "southern_italy": "southern",
}

#: The region of an AOI named ``it-<region>`` (``it-valle-d-aosta``), as
#: e-ITALICA spells it: rainfall-thresholds fits radar lines per region.
_REGIONE_DI_AOI: dict[str, str] = {
    "it-" + re.sub(r"[^a-z]+", "-", nome.lower()).strip("-"): nome
    for nome in ISTAT_REGIONS.values()
}


def _norm_slope(slope_deg: float | None, saturation_deg: float) -> float:
    if slope_deg is None or saturation_deg <= 0:
        return 0.0
    return _clamp01(slope_deg / saturation_deg)


def _norm_iffi_density(density: float | None, saturation: float) -> float:
    """``iffi_density_500`` scaled to [0, 1], saturating at ``saturation``
    features per cell (``static.iffi_density_saturation`` in the YAML)."""
    if density is None or density <= 0 or saturation <= 0:
        return 0.0
    return _clamp01(density / saturation)


def _norm_caine(excess: float) -> float:
    return _clamp01(excess / _CAINE_LOG_EXCESS_CAP)


def _snow_factor(bundle: CellFeatureBundle, *, snow: SnowBlock | None) -> float:
    """Rain-on-snow loading: 24 h rain on a standing snowpack, ramped to 1
    at ``ros_rain_scale_mm``. 0 without a snowpack or a YAML snow block."""
    if snow is None:
        return 0.0
    depth = bundle.dynamic.snow_depth_m
    if depth is None or depth < snow.ros_min_depth_m:
        return 0.0
    cutoff = bundle.dynamic.valuation_time - timedelta(hours=24)
    rain_24h = sum(
        s.precipitation_mm
        for s in bundle.dynamic.rainfall.samples
        if s.timestamp >= cutoff and s.precipitation_mm is not None
    )
    return _clamp01(rain_24h / snow.ros_rain_scale_mm)


def _soil_sigmoid(value: float | None, *, soil: SoilBlock) -> float:
    if value is None:
        return 0.5
    z = soil.sigmoid_steepness * (value - soil.sigmoid_center)
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


#: Shared with the wildfire engine — the cutoffs differ, the boundary logic
#: does not. Kept as a module-level alias so the existing call sites and the
#: tests that patch `_classify` keep working.
_classify = classify_score


@dataclass(frozen=True, slots=True)
class _StaticAggregate:
    s: float
    breakdown: StaticBreakdown


@dataclass(frozen=True, slots=True)
class _MeteoAggregate:
    m: float
    breakdown: MeteoBreakdown
    #: Il termine d'innesco che entra in M (Caine, la cumulata o il sensore).
    innesco: float = 0.0
    #: Falso se il YAML vuole la cumulata e la cella, senza riferimento, è
    #: ricaduta su Caine: il cancello è stato misurato sulla cumulata (#676),
    #: e chiuderlo su Caine farebbe di un dato mancante un «Basso».
    innesco_atteso: bool = True


class MultiFactorScoringEngine(ScoringEngine[ComponentBreakdown]):
    """Stateless engine bound to a :class:`RegionalThresholds`."""

    def __init__(
        self,
        thresholds: RegionalThresholds | None = None,
        *,
        flood_engine: FloodScoringEngine | None = None,
    ) -> None:
        self._t: RegionalThresholds = thresholds or load_regional_thresholds()
        # Read only with `flood_forecast.h_source: flood_engine` (#26); loaded
        # from the calibration folder on first use when not given.
        self._flood: FloodScoringEngine | None = flood_engine
        # The floor reuses the operational event reconstruction (same physical
        # event) but a lower T2 threshold line. Built once, per engine.
        self._caine_floor: CaineBlock | None = self._build_caine_floor()

    def _build_caine_floor(self) -> CaineBlock | None:
        floor = self._t.rain_floor
        if floor is None:
            return None
        return CaineBlock(
            event_reconstruction=self._t.caine.event_reconstruction,
            macroregions={
                name: CaineMacroregion(alpha=mr.alpha, beta=mr.beta)
                for name, mr in floor.macroregions.items()
            },
        )

    # ------------------------------------------------------------------
    # Static component
    # ------------------------------------------------------------------
    def _iffi(self, bundle: CellFeatureBundle) -> tuple[float, IffiStrato | None, float | None]:
        """The IFFI term, the IFFI stratum of the cell and the correction applied (#22).

        Without ``static.iffi_affidabilita.attiva``, or without the
        reliability of the municipality, the term is the one it was.
        """
        density = bundle.static.iffi_density_500
        saturation = self._t.static.iffi_density_saturation
        inventario = bundle.iffi_inventario
        if inventario is None:
            return _norm_iffi_density(density, saturation), None, None
        # The stratum of the backtest harness (#23), so the two cannot disagree.
        strato: IffiStrato = "thin" if iffi_stratum(inventario) == "thin" else "surveyed"
        cfg = self._t.static.iffi_affidabilita
        if cfg is None or not cfg.attiva or inventario.rispetto_italia is None or density is None:
            return _norm_iffi_density(density, saturation), strato, None
        r = min(1.0, max(cfg.minimo, inventario.rispetto_italia / cfg.riferimento))
        return _norm_iffi_density(density / r, saturation), strato, r

    def _static(self, bundle: CellFeatureBundle) -> _StaticAggregate:
        w = self._t.static.weights
        sat = self._t.static.slope_saturation_deg
        sf = bundle.static

        susc = _clamp01(sf.susc_ispra) if sf.susc_ispra is not None else 0.0
        iffi, iffi_strato, iffi_correzione = self._iffi(bundle)
        slope = _norm_slope(sf.slope_deg, sat)
        pai = _clamp01(sf.pai_class_norm) if sf.pai_class_norm is not None else 0.0
        litho = _clamp01(sf.litho_weight) if sf.litho_weight is not None else 0.0

        s = (
            w.susc_ispra * susc
            + w.iffi_density * iffi
            + w.slope * slope
            + w.pai * pai
            + w.litho_weight * litho
        )
        # #19: a term without its input counts 0, as before, and says it is unknown.
        ignoti = tuple(
            nome
            for nome, valore in (
                ("susc_ispra", sf.susc_ispra),
                ("iffi_density", sf.iffi_density_500),
                ("slope", sf.slope_deg),
                ("pai", sf.pai_class_norm),
                ("litho_weight", sf.litho_weight),
            )
            if valore is None
        )
        # #28: the layers a susceptibility model would read; reported, not scored.
        strati_ignoti = tuple(
            nome for nome, campo in STATIC_LAYERS.items() if getattr(sf, campo) is None
        )
        return _StaticAggregate(
            s=_clamp01(s),
            breakdown=StaticBreakdown(
                susc_ispra=susc,
                iffi_density=iffi,
                slope=slope,
                pai=pai,
                litho_weight=litho,
                ignoti=ignoti,
                strati_ignoti=strati_ignoti,
                iffi_strato=iffi_strato,
                iffi_correzione=iffi_correzione,
            ),
        )

    def _macroregion(self, bundle: CellFeatureBundle) -> str:
        """Quale curva regionale vale per questa cella.

        La risoluzione sta qui e non nei chiamanti perché i chiamanti erano
        quattro e nessuno la faceva (#122): l'unico modo perché il quinto non
        ripeta l'errore è che non debba fare niente. Un bundle che dichiara
        la macroregione vince — serve ai test e ai confronti fra curve.
        """
        if bundle.macroregion is not None:
            return bundle.macroregion
        return self._t.macroregion_for(bundle.aoi_id)

    def _per_pioggia(
        self, bundle: CellFeatureBundle, *, riduzione: float
    ) -> tuple[InnescoPioggia, ...]:
        """Each rain of the series against the line of that rain (#25).

        For one rain the hours of the others are not measured (``None``): the
        radar did not read the hours the model filled, and a forecast is not
        a radar reading. Gauges and model rain keep the Caine curve of the
        calibration; radar and Merging rain the line rainfall-thresholds
        chose for the region of the AOI (``it-liguria`` → Liguria) or, without
        one, for the macroregion. A line fitted on another rain (Merging has
        none of its own) is scaled by ``caine.radar_gauge_factor``. Every line
        is lowered by a recent earthquake, as the Caine curve is.
        """
        caine = self._t.caine
        macroregione = self._macroregion(bundle)
        campioni = bundle.dynamic.rainfall.samples
        piogge = bundle.dynamic.rainfall.rains
        letture: list[InnescoPioggia] = []
        for pioggia in (p for p in _ORDINE_PIOGGE if p in piogge):
            fattore = 1.0
            if pioggia == "radar_sri" or pioggia == "merging":
                scelta = choose_threshold(
                    _REGIONE_DI_AOI.get(bundle.aoi_id)
                    or _AREA_DI_MACROREGIONE.get(macroregione, "italy"),
                    rain=pioggia,
                )
                linea: PowerLawThreshold = scelta.threshold
                if scelta.fitted.rain != pioggia:
                    fattore = caine.radar_gauge_factor.get(pioggia, 1.0)
                    if fattore != 1.0:
                        linea = linea.scaled(fattore)
                if riduzione > 0.0:
                    linea = linea.scaled(1.0 - riduzione)
                fonte = InnescoPioggia(
                    pioggia=pioggia,
                    caine_excess=0.0,
                    soglia_alpha=linea.alpha,
                    soglia_beta=linea.beta,
                    soglia_fonte="rainfall-thresholds",
                    area=scelta.area,
                    soglia_tarata=scelta.calibrated,
                    radar_gauge_factor=fattore,
                    motivi=scelta.reasons,
                )
            else:
                linea = soglia(caine, macroregione, 1.0 - riduzione)
                fonte = InnescoPioggia(
                    pioggia=pioggia,
                    caine_excess=0.0,
                    soglia_alpha=linea.alpha,
                    soglia_beta=linea.beta,
                    soglia_fonte="caine",
                    area=macroregione,
                )
            sola = [
                c
                if (c.rain or "model") == pioggia
                else RainfallSample(timestamp=c.timestamp, precipitation_mm=None, rain=c.rain)
                for c in campioni
            ]
            eccesso, evento = compute_against(sola, linea, caine=caine)
            bordi = evento is not None and bordi_non_misurati(
                sola, evento, no_rain_break_hours=caine.event_reconstruction.no_rain_break_hours
            )
            letture.append(
                fonte.model_copy(
                    update={
                        "caine_excess": eccesso,
                        "evento_pioggia": evento_contro(evento, linea, bordi_non_misurati=bordi),
                    }
                )
            )
        return tuple(letture)

    def _ripieghi(self, bundle: CellFeatureBundle) -> dict[str, bool]:
        """Which fallbacks this cell did *not* need (#21), as signals: ``True`` = the real thing.

        ``soglia_regionale``: the macroregion has its own Caine curve, and its
        own flood-forecast block when there is one, instead of the national
        ``italy_default``. ``pericolo_idraulico``: the ISPRA flood hazard
        class is known, instead of H = 0. The PAI is in
        ``StaticBreakdown.ignoti``. The numbers do not change.
        """
        regione = self._macroregion(bundle)
        ff = self._t.flood_forecast
        return {
            "soglia_regionale": curva_regionale(self._t.caine, regione)
            and (ff is None or regione in ff.macroregions),
            "pericolo_idraulico": bundle.static.flood_hazard_norm is not None,
        }

    # ------------------------------------------------------------------
    # Meteo component
    # ------------------------------------------------------------------
    def _meteo(self, bundle: CellFeatureBundle) -> _MeteoAggregate:
        w = self._t.meteo.weights
        # #441: un terremoto forte abbassa la soglia per mesi; 0 senza il blocco.
        riduzione = riduzione_soglia_pioggia(
            bundle.dynamic.seismic_history,
            as_of=bundle.dynamic.valuation_time,
            seismic=self._t.seismic,
        )
        per_pioggia: tuple[InnescoPioggia, ...] | None = None
        evento_bd: EventoPioggia | None
        if any(p in RADAR_RAINS for p in bundle.dynamic.rainfall.rains):
            # #25: radar or Merging hours, each rain against its own line; the
            # trigger is the rain furthest above its line.
            per_pioggia = self._per_pioggia(bundle, riduzione=riduzione)
            piu_sopra = max(
                per_pioggia, key=lambda p: (p.caine_excess, p.evento_pioggia is not None)
            )
            caine_excess_val = piu_sopra.caine_excess
            evento_bd = piu_sopra.evento_pioggia
        else:
            caine_excess_val, evento = compute_caine(
                bundle.dynamic.rainfall,
                caine=self._t.caine,
                macroregion=self._macroregion(bundle),
                alpha_factor=1.0 - riduzione,
            )
            evento_bd = evento_contro(
                evento,
                soglia(self._t.caine, self._macroregion(bundle), 1.0 - riduzione),
                bordi_non_misurati=evento is not None
                and bordi_non_misurati(
                    bundle.dynamic.rainfall.samples,
                    evento,
                    no_rain_break_hours=self._t.caine.event_reconstruction.no_rain_break_hours,
                ),
            )
        caine_norm = _norm_caine(caine_excess_val)
        innesco = caine_norm
        cumulata_norm: float | None = None
        cum = self._t.cumulata
        riferimento = bundle.static.pioggia_riferimento_mm
        if cum is not None and riferimento is not None:
            fine = bundle.dynamic.valuation_time
            inizio = fine - timedelta(hours=cum.window_hours)
            # Le ore non misurate (#19) non entrano: la cumulata è un minimo.
            ore = [
                s.precipitation_mm
                for s in bundle.dynamic.rainfall.samples
                if inizio < s.timestamp <= fine and s.precipitation_mm is not None
            ]
            # Nessuna ora nella finestra è una pioggia non letta (Open-Meteo
            # degradato), non una pioggia nulla: contarla zero chiuderebbe il
            # cancello su tutta l'Italia e la mappa direbbe «Basso».
            if ore:
                metro = cum.saturazione * (1.0 - riduzione)
                cumulata_norm = _clamp01(sum(ore) / (metro * riferimento))
                for durata in cum.durate_lunghe:
                    rif = bundle.static.pioggia_riferimento_lunghe_mm.get(durata)
                    if rif is None:
                        continue
                    da = fine - timedelta(hours=durata)
                    mm = sum(
                        s.precipitation_mm
                        for s in bundle.dynamic.rainfall.samples
                        if da < s.timestamp <= fine and s.precipitation_mm is not None
                    )
                    cumulata_norm = max(cumulata_norm, _clamp01(mm / (metro * rif)))
                innesco = (
                    cumulata_norm if cum.modo == "sostituisce" else max(caine_norm, cumulata_norm)
                )

        api_f = api_factor(
            bundle.dynamic.api_30_mm,
            api=self._t.api,
            baseline_mm=bundle.dynamic.api_baseline_mm,
            sigma_mm=bundle.dynamic.api_sigma_mm,
        )
        soil_f = _soil_sigmoid(bundle.dynamic.soil_moisture_0_7, soil=self._t.soil)

        # V1.5 — measured-over-modeled override (§2.9). When the cell
        # carries in-situ readings, they replace the Open-Meteo / soil
        # estimates for the duration of this scoring call. The list of
        # overridden inputs is recorded on the breakdown for auditability.
        innesco_atteso = cum is None or cumulata_norm is not None
        overrides: list[str] = []
        sensor = bundle.dynamic.sensor_features
        if sensor is not None:
            scales = self._t.sensor_scales
            if sensor.rainfall_mm is not None:
                if scales is None:
                    # Before #20: saturates at min_event_mm (2 mm).
                    caine_norm = _clamp01(
                        sensor.rainfall_mm
                        / max(self._t.caine.event_reconstruction.min_event_mm, 1e-6)
                    )
                else:
                    # #20: the reading against the cell's Caine curve, like
                    # the modelled rain (one bucket = one event of D hours).
                    durata_h = scales.rainfall.bucket_hours
                    lettura = RainfallEvent(
                        start=sensor.bucket,
                        end=sensor.bucket + timedelta(hours=durata_h),
                        duration_hours=durata_h,
                        total_mm=sensor.rainfall_mm,
                        source="sensor",
                    )
                    caine_norm = _norm_caine(
                        caine_excess(
                            lettura,
                            caine=self._t.caine,
                            macroregion=self._macroregion(bundle),
                            alpha_factor=1.0 - riduzione,
                        )
                    )
                innesco = caine_norm
                innesco_atteso = True
                overrides.append("caine")
            if sensor.pore_pressure_kpa is not None:
                # kPa over a scale in kPa (#20); without the block, the old
                # division by api.sigmoid_sigma_mm (mm).
                scala_kpa = (
                    self._t.api.sigmoid_sigma_mm
                    if scales is None
                    else scales.pore_pressure.scale_kpa
                )
                api_f = _clamp01(sensor.pore_pressure_kpa / scala_kpa)
                overrides.append("api")
            if sensor.soil_moisture is not None:
                soil_f = _soil_sigmoid(sensor.soil_moisture, soil=self._t.soil)
                overrides.append("soil")

        snow_f = _snow_factor(bundle, snow=self._t.snow)

        # #19: which inputs arrived. The numbers above stay what they were (0
        # for a rain not read, 0.5 for an API or a soil moisture not read):
        # these say which of them are placeholders. A sensor that replaced an
        # input measured it.
        segnali = {
            "pioggia": bundle.dynamic.rainfall.measured or "caine" in overrides,
            "api": bundle.dynamic.api_30_mm is not None or "api" in overrides,
            "umidita_suolo": bundle.dynamic.soil_moisture_0_7 is not None or "soil" in overrides,
            **self._ripieghi(bundle),
        }

        # Rain-on-snow is an additive, capped bonus (not a reweighting) so a
        # bundle without snowpack scores byte-identical to the pre-snow engine.
        snow_weight = self._t.snow.weight if self._t.snow is not None else 0.0
        m = w.caine * innesco + w.api * api_f + w.soil * soil_f + snow_weight * snow_f
        return _MeteoAggregate(
            m=_clamp01(m),
            innesco=innesco,
            innesco_atteso=innesco_atteso,
            breakdown=MeteoBreakdown(
                caine_excess=caine_excess_val,
                caine_norm=caine_norm,
                api_factor=api_f,
                soil_factor=soil_f,
                snow_factor=snow_f,
                cumulata_norm=cumulata_norm,
                riduzione_sismica=riduzione,
                evento_pioggia=evento_bd,
                measured_overrides=tuple(overrides),
                segnali=segnali,
                per_pioggia=per_pioggia,
            ),
        )

    # ------------------------------------------------------------------
    # Hydrology uplift
    # ------------------------------------------------------------------
    def _flood_bonus(self, bundle: CellFeatureBundle) -> float:
        """The dynamic uplift of H (#8): 0 without a ``flood_forecast`` block.

        ``h_source: formula`` (the default) is the pluvial/fluvial/coastal
        sigmoids × the ISPRA hazard, as before; ``flood_engine`` reads the
        signal from :class:`FloodScoringEngine` on the same bundle (#26).
        """
        cfg = self._t.flood_forecast
        if cfg is None:
            return 0.0
        if cfg.h_source == "flood_engine":
            if bundle.static.flood_hazard_norm is None:
                return 0.0
            return flood_engine_bonus(
                flood_score=self._flood_engine().score(bundle).score,
                coastal_surge_norm=bundle.dynamic.coastal_surge_norm,
                flood_hazard_norm=bundle.static.flood_hazard_norm,
                cfg=cfg,
            )
        return flood_forecast_bonus(
            rain_72h_mm=bundle.dynamic.flood_forecast_rain_72h_mm,
            river_discharge_ratio=bundle.dynamic.river_discharge_ratio,
            coastal_surge_norm=bundle.dynamic.coastal_surge_norm,
            flood_hazard_norm=bundle.static.flood_hazard_norm,
            macroregion=self._macroregion(bundle),
            cfg=cfg,
        )

    def _flood_engine(self) -> FloodScoringEngine:
        """The flood engine H reads with ``h_source: flood_engine``: given, or the calibration's."""
        if self._flood is None:
            loaded = load_hazard_thresholds(HazardType.FLOOD)
            if not isinstance(loaded, FloodThresholds):
                raise TypeError(f"flood YAML validated as {type(loaded).__name__}")
            self._flood = FloodScoringEngine(loaded)
        return self._flood

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_rescued_by_floor(self, bundle: CellFeatureBundle) -> bool:
        """Issue #20 — pure predicate: does this cell cross the permissive rain
        floor (T2) with enough antecedent wetness to warrant scoring?

        ``True`` ⇒ the national tiering step MUST evaluate this cell even if its
        susceptibility tier is low, so an exceptional rain event on a cell with
        an incomplete IFFI inventory is never missed in silence. ``False`` when
        no ``rain_floor`` block is configured (backward-compatible: no rescue).

        Conditioned on the soil-moisture sigmoid: identical rain rescues a
        saturated cell but not a dry one. No DB, no network — safe to call for
        every candidate cell before the meteo budget is spent.
        """
        floor = self._t.rain_floor
        if floor is None or self._caine_floor is None:
            return False
        # La soglia minima scende come quella piena (#441): una cella scossa
        # di recente non si perde nel tiering per una pioggia ora pericolosa.
        riduzione = riduzione_soglia_pioggia(
            bundle.dynamic.seismic_history,
            as_of=bundle.dynamic.valuation_time,
            seismic=self._t.seismic,
        )
        excess, _event = compute_caine(
            bundle.dynamic.rainfall,
            caine=self._caine_floor,
            macroregion=self._macroregion(bundle),
            alpha_factor=1.0 - riduzione,
        )
        if excess <= 0.0:
            return False
        wetness = _soil_sigmoid(bundle.dynamic.soil_moisture_0_7, soil=self._t.soil)
        return wetness >= floor.wetness_min

    def score(self, bundle: CellFeatureBundle) -> RiskScore[ComponentBreakdown]:
        """Score one cell at one moment. Pure, deterministic.

        V1.5: when the bundle carries a :class:`SensorFeatures` *and*
        a YAML kinematic block is configured, K is computed and the
        top-level weights are renormalised so ``w_K + (scaled S/M/E/F/H)
        = 1``. With no sensor features (or no YAML block), the score is
        byte-for-byte identical to V1.
        """
        static = self._static(bundle)
        meteo = self._meteo(bundle)
        _pga, e = compute_seismic(
            bundle.dynamic.seismic_history,
            as_of=bundle.dynamic.valuation_time,
            seismic=self._t.seismic,
        )
        # #27: da dove viene la PGA che fa E, come segnale; i numeri non cambiano.
        meteo_terms = meteo.breakdown
        fonte = (
            fonte_pga(
                bundle.dynamic.seismic_history,
                as_of=bundle.dynamic.valuation_time,
                seismic=self._t.seismic,
            )
            if e > 0.0
            else None
        )
        if fonte is not None and meteo_terms.segnali is not None:
            meteo_terms = meteo_terms.model_copy(
                update={"segnali": {**meteo_terms.segnali, **segnali_pga(fonte)}}
            )
        # La severità del bruciato attenua l'ampiezza della campana, non la
        # sua forma (#67): con `fire_severity=None` il fattore F è identico a
        # prima, quindi nessun ricalibro è obbligato.
        f = post_fire_factor(
            bundle.dynamic.months_since_fire,
            post_fire=self._t.post_fire,
            severity=bundle.dynamic.fire_severity,
        )
        fire_severity_mult = severity_multiplier(
            bundle.dynamic.fire_severity, post_fire=self._t.post_fire
        )
        # H (hydrology) is the ISPRA Mosaicatura Idraulica per-cell
        # flood-hazard class, mapped through the same AA/P1..P4 ladder
        # as PAI. NULL ⇒ keeps the V1 baseline `h = 0` so behaviour is
        # byte-identical for operational DBs whose bootstrap has not
        # loaded the mosaic yet.
        h_static = (
            _clamp01(bundle.static.flood_hazard_norm)
            if bundle.static.flood_hazard_norm is not None
            else 0.0
        )
        h = _clamp01(h_static + self._flood_bonus(bundle))

        k_value, k_breakdown = compute_kinematic(
            bundle.dynamic.sensor_features,
            kinematic=self._t.kinematic,
        )

        w = self._t.weights
        kinematic_block = self._t.kinematic
        monitored = (
            kinematic_block is not None
            and bundle.dynamic.sensor_features is not None
            and bundle.dynamic.sensor_features.has_kinematic_signal
        )
        if monitored and kinematic_block is not None:
            w_k = kinematic_block.weights.k
            remaining = 1.0 - w_k
            total = w_k * k_value + remaining * (
                w.static * static.s
                + w.meteo * meteo.m
                + w.seismic * e
                + w.fire * f
                + w.hydrology * h
            )
        else:
            # Pure V1 path — K is zero, weights untouched.
            k_breakdown = (
                k_breakdown if bundle.dynamic.sensor_features is not None else KinematicBreakdown()
            )
            total = (
                w.static * static.s
                + w.meteo * meteo.m
                + w.seismic * e
                + w.fire * f
                + w.hydrology * h
            )
        score_val = _clamp01(total)
        cancello = self._t.cancello_innesco
        if (
            cancello is not None
            and meteo.innesco_atteso
            and not monitored
            and e <= 0.0
            and meteo.innesco <= cancello.soglia
        ):
            score_val = min(score_val, cancello.tetto)

        return RiskScore(
            score=score_val,
            level=_classify(score_val, self._t.classes),
            breakdown=ComponentBreakdown(
                s=static.s,
                m=meteo.m,
                e=e,
                f=f,
                h=h,
                k=k_value if monitored else 0.0,
                static_terms=static.breakdown,
                meteo_terms=meteo_terms,
                kinematic_terms=k_breakdown if monitored else None,
                fire_severity_multiplier=fire_severity_mult,
                fire_severity=bundle.dynamic.fire_severity,
            ),
            model_version=self._t.model_version,
            monitored=monitored,
            hard_escalation=k_breakdown.hard_escalation if monitored else False,
        )


def score(
    bundle: CellFeatureBundle,
    *,
    thresholds: RegionalThresholds | None = None,
) -> RiskScore[ComponentBreakdown]:
    """Functional convenience wrapper around :class:`MultiFactorScoringEngine`."""
    return MultiFactorScoringEngine(thresholds).score(bundle)

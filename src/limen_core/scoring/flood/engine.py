"""Deterministic flood engine (#63).

    score = susceptibilità × max(pluviale, fluviale)

**A maximum, not a sum.** The two triggers are different ways for the same
cell to end up under water; a cell is not more flooded because both could
happen. Whichever is worse is what an operator has to plan for, and summing
them would let two moderate signals invent a severe one.

**Susceptibility multiplies rather than adds**, unlike the wildfire engine's
``base`` term. There is no equivalent of "fire arrives from outside": water
goes downhill, so a cell that the hydraulic mosaic puts on high ground does
not flood however hard it rains next door. Below ``susceptibility.floor`` the
engine short-circuits to zero.

**La cascata incendio → alluvione** (#58) entra qui e non dopo il motore: un
suolo percorso dal fuoco è idrofobico, quindi la stessa pioggia scorre invece
di infiltrarsi. È fisica del ramo pluviale, e applicarla come correzione a
punteggio già calcolato lascerebbe `score` e `breakdown` a raccontare due
cose diverse. Il moltiplicatore finisce nel breakdown, così un operatore vede
di quanto e perché.

Amplifica il **solo** ramo pluviale: un incendio a valle non fa crescere un
fiume a monte.

Pure: no DB, no network, no LLM. La suscettibilità viene dal mosaico
idraulico ISPRA già normalizzato per cella, i due segnali dinamici li
recupera il workflow, e i mesi dall'incendio arrivano da FireCheck — che gira
in ogni workflow, quindi la cascata non ha bisogno di uno sweep in più.
"""

from __future__ import annotations

from limen_core.cascades import CascadeRules, load_cascades
from limen_core.cascades.rules import post_fire_flood_multiplier
from limen_core.flood import FluvialEvidence, hold_back
from limen_core.models.risk import (
    CellFeatureBundle,
    DynamicInputs,
    FloodBreakdown,
    RiskScore,
)
from limen_core.scoring.base import ScoringEngine, classify_score
from limen_core.scoring.flood.trigger import (
    fluvial_trigger,
    pluvial_trigger,
    rarity_trigger,
    soglie_pioggia,
)
from limen_core.scoring.regional_thresholds import FloodThresholds, FluvialBlock


class FloodScoringEngine(ScoringEngine[FloodBreakdown]):
    """``ScoringEngine[FloodBreakdown]`` — the V1 baseline for flood."""

    def __init__(
        self, thresholds: FloodThresholds, *, cascades: CascadeRules | None = None
    ) -> None:
        self._t = thresholds
        # Caricate qui e non a ogni cella: sono configurazione, non stato.
        self._cascades = cascades if cascades is not None else load_cascades()

    @property
    def model_version(self) -> str:
        return self._t.model_version

    def score(self, bundle: CellFeatureBundle) -> RiskScore[FloodBreakdown]:
        t = self._t
        static = bundle.static
        dyn = bundle.dynamic

        # An unmapped cell is not a safe cell: the mosaic covers the basins
        # that were officially studied, and "not studied" is not "not
        # floodable". It gets a low floor rather than a zero.
        # Il blocco `terrain` (#469) abbassa la classe dove la cella sta alta sul
        # fondo valle; senza il blocco è la classe del mosaico, com'era.
        mappa = t.mapped_class(static.flood_hazard_norm, static.quota_sul_fondo_m)
        susceptibility = t.susceptibility.unmapped if mappa is None else mappa
        # Dentro la mappa le classi ISPRA sono tre, e migliaia di celle hanno
        # la stessa suscettibilità. L'acqua temporanea vista dal satellite dice
        # quali di loro l'acqua la tengono davvero (#420). Solo le mappate:
        # fuori EMS ha osservato troppo poco per misurare.
        ww = t.water_wetness
        temp = static.water_wetness_temp
        if ww is not None and mappa is not None and temp is not None:
            fattore = ww.min_factor + (ww.max_factor - ww.min_factor) * min(1.0, temp / ww.full)
            susceptibility = min(1.0, susceptibility * fattore)

        # La finestra comincia adesso, quindi un nubifragio in corso esce dalla
        # previsione mentre cade (#199): a Melito la previsione dava 20 mm, il
        # radar ne aveva misurati 152. L'osservata più la prevista sulle ore
        # che restano ricompone una finestra della stessa lunghezza; vale la
        # maggiore delle due letture.
        # Il nowcast radar (#643) prende il posto della prevista sul resto della
        # finestra quando è maggiore: copre solo le prossime ore, quindi non la
        # sostituisce mai al ribasso.
        rain = dyn.flood_forecast_rain_72h_mm
        oss = t.pluvial.observed
        avanti = dyn.flood_rain_ahead_mm if oss is not None and oss.nowcast is not None else None
        # Senza la prevista sul resto (un'ora mancante in quelle ore, Limen #990)
        # né una sull'intera finestra, l'osservata più il nowcast è una
        # cumulata parziale: il nowcast copre solo i prossimi minuti. È un
        # limite inferiore, che può rassicurare solo quando è basso: se
        # l'osservata da sola raggiunge già la soglia la pioggia è misurata
        # (un nubifragio visto dal radar non si perde con Open-Meteo giù),
        # altrimenti resta non misurata invece di valere «osservata + 0».
        soglie = soglie_pioggia(t.pluvial, dyn.flood_rain_quantiles)
        limite_inferiore = False
        osservata = dyn.flood_rain_observed_mm
        if osservata is not None:
            completa = dyn.flood_rain_head_mm is not None or rain is not None
            limite_inferiore = not completa and osservata >= soglie[0]
            if completa or limite_inferiore:
                resto = max(dyn.flood_rain_head_mm or 0.0, avanti or 0.0)
                rain = max(rain or 0.0, osservata + resto)

        pluvial = pluvial_trigger(
            rain,
            soil_moisture=dyn.soil_moisture_0_7,
            imperviousness=static.imperviousness_norm,
            pluvial=t.pluvial,
            imperviousness_cfg=t.imperviousness,
            soglie=soglie,
        )
        rarita = oss.rarity if oss is not None else None
        if rarita is not None and dyn.flood_rain_observed_years is not None:
            pluvial = max(pluvial, rarity_trigger(dyn.flood_rain_observed_years, rarita))
        # Cascata incendio → alluvione, sul solo ramo pluviale.
        post_fire = post_fire_flood_multiplier(
            dyn.months_since_fire, rule=self._cascades.post_fire_flood
        )
        pluvial = min(pluvial * post_fire, 1.0)

        fluvial_unweighted = fluvial_trigger(dyn.river_discharge_ratio, fluvial=t.fluvial)
        fluvial, hold, segnali_fiume = _glofas_checks(fluvial_unweighted, dyn, t.fluvial)

        # La mappa ISPRA dice dove esce un fiume, non dove un nubifragio allaga
        # una strada (#198): fuori dalla mappa il ramo pluviale ha una
        # suscettibilità sua, che parte dal valore di ripiego e sale verso
        # `max` quanto più la cella è costruita e piana. Dove la mappa c'è
        # resta lei l'autorità: estendere il termine alle celle mappate
        # prendeva 8 allagamenti EMS in più in Lombardia al prezzo di falsi
        # allarmi dal 43 al 49%. Il ramo fluviale non cambia.
        susc_pioggia = susceptibility
        cfg = t.pluvial_susceptibility
        # Solo le celle davvero fuori dal mosaico (#198, tarato su quelle): una P3
        # declassata dal terreno (#469) non riprende la spinta urbana, o una
        # cella più alta finirebbe sopra una intermedia.
        if cfg is not None and static.flood_hazard_norm is None:
            citta = min(1.0, (static.imperviousness_norm or 0.0) / cfg.impervious_full)
            piano = (
                max(0.0, 1.0 - static.slope_deg / cfg.flat_slope_deg)
                if static.slope_deg is not None
                else 0.0
            )
            susc_pioggia = max(
                susceptibility, susceptibility + (cfg.max - susceptibility) * citta * piano
            )

        floor = t.susceptibility.floor
        da_fiume = 0.0 if susceptibility < floor else susceptibility * fluvial
        da_pioggia = 0.0 if susc_pioggia < floor else susc_pioggia * pluvial
        score = min(max(da_fiume, da_pioggia), 1.0)

        return RiskScore[FloodBreakdown](
            score=score,
            level=classify_score(score, t.classes),
            breakdown=FloodBreakdown(
                susceptibility=susceptibility,
                pluvial_susceptibility=susc_pioggia,
                pluvial=pluvial,
                fluvial=fluvial,
                # Il mosaico la mappa: dirlo «fuori dalle zone mappate» sarebbe falso,
                # anche quando il terreno ne abbassa la classe (#469).
                mapped=static.flood_hazard_norm is not None,
                discharge_ratio=dyn.river_discharge_ratio,
                rain_mm=rain,
                rain_lower_bound=limite_inferiore,
                rain_observed_mm=dyn.flood_rain_observed_mm,
                rain_observed_years=dyn.flood_rain_observed_years,
                rain_ahead_mm=dyn.flood_rain_ahead_mm,
                rain_threshold_mm=soglie[0],
                rain_saturation_mm=soglie[1],
                post_fire_multiplier=post_fire,
                months_since_fire=dyn.months_since_fire,
                fluvial_unweighted=None if segnali_fiume is None else fluvial_unweighted,
                fluvial_hold_back=hold,
                segnali_fiume=segnali_fiume,
            ),
            model_version=t.model_version,
        )


#: The reasons of ``hold_back`` that speak of the ensemble, and of the river's size.
_ENSEMBLE_REASONS = frozenset({"few_members", "first_run"})
_SIZE_REASONS = frozenset({"no_river", "river_blind_to_flash"})


def _glofas_checks(
    fluvial: float, dyn: DynamicInputs, cfg: FluvialBlock
) -> tuple[float, tuple[str, ...] | None, dict[str, bool] | None]:
    """The fluvial trigger after the GloFAS checks (#26), the reasons acted on, the signals.

    Both blocks off: the trigger as it is, ``None``, ``None`` -- the engine
    of before. ``small_rivers`` on: a river of a blind size, or none, sets
    the trigger to 0 (the score is then the pluvial path's). ``ensemble`` on:
    few members or a first run multiply it by ``held_back_factor``. The
    reasons are :func:`limen_core.flood.hold_back`'s, unknown share or runs
    included: a forecast nobody vouched for is not a credible one.
    """
    ens, small = cfg.ensemble, cfg.small_rivers
    if ens is None and small is None:
        return fluvial, None, None
    evidence = FluvialEvidence(
        ratio=dyn.river_discharge_ratio,
        years=None,
        members_over=None,
        members=None,
        share=dyn.river_members_share,
        runs_in_a_row=dyn.river_runs_in_a_row,
        # A size not read is no size hold_back knows: it gives no size reason.
        river_size=dyn.river_size if dyn.river_size is not None else "unknown",
        river_trust="unknown",
        record={},
    )
    reasons = hold_back(
        evidence,
        min_share=ens.min_share if ens is not None else 0.0,
        min_runs=ens.min_runs if ens is not None else 1,
        blind_sizes=small.blind_sizes if small is not None else (),
    )
    acted: list[str] = []
    segnali: dict[str, bool] = {}
    if small is not None:
        blind = [r for r in reasons if r in _SIZE_REASONS]
        acted.extend(blind)
        if blind:
            fluvial = 0.0
        segnali["fiume_visibile"] = dyn.river_size is not None and not blind
    if ens is not None:
        weak = [r for r in reasons if r in _ENSEMBLE_REASONS]
        acted.extend(weak)
        if weak:
            fluvial *= ens.held_back_factor
        segnali["accordo_ensemble"] = not weak
    return fluvial, tuple(acted), segnali


__all__ = ["FloodScoringEngine"]

# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.17.3] - 2026-12-16

### Changed

- rainfall-thresholds is accepted from 0.7.1 up to 0.8 (`>=0.7.1,<0.9`, it
  was `~=0.7.1`), so Limen can take 0.8.0 and its TSS, ROC curve and
  `best_cutoff`. limen-core uses none of them: nothing changes here, and the
  tests pass on 0.8.0.

## [0.17.2] - 2026-12-10

### Changed

- Flood engine (Limen #713): observed radar rain with neither the forecast
  for the rest of the window nor a whole-window forecast is a lower bound,
  and it can only reassure when it is low. When the observed rain alone
  reaches the cell's pluvial threshold (the one `soglie_pioggia` already
  gives the trigger), the rain is measured again: `rain_mm` is the observed
  rain (plus the nowcast, when its block is on), the trigger is computed from
  it as before 0.17.1, `segnali()["pioggia"]` is true and the new
  `FloodBreakdown.rain_lower_bound` is true. Below the threshold it stays not
  measured, as in 0.17.1. `rain_lower_bound` enters `factors_payload()` only
  when true, so complete readings are byte-identical.

## [0.17.1] - 2026-12-10

### Fixed

- Flood engine: observed radar rain with no forecast for the rest of the
  window (`flood_rain_head_mm` `None`, an hour missing in those hours, Limen
  #990, #713) and no whole-window forecast is no longer merged as `observed +
  0`. The total is partial, so the pluvial rain stays not measured
  (`rain_mm` `None`, `segnali()["pioggia"]` false) instead of reading as a
  complete window. The nowcast only covers the next minutes and does not fill
  the gap. With a whole-window forecast, or with the remainder, the merge is
  unchanged.

### Changed

- `dpc-radar` 0.9.1 in the lock (the constraint `~=0.9.0` already allows it):
  no library change, only its rain map and development dependencies.

## [0.17.0] - 2026-12-06

### Added

- Strict benchmark gates (#62, Limen #826):
  - `verification.strict_cutoff`, the alert budget that never exceeds
    `floor(share * n)`. Ties rise to the next distinct value, and it reports
    `n`, `budget`, `fired`, `excluded` and the `unit` of the denominator, so
    cell-hours, samples and municipality-days are never confused. The share
    is read as the ratio it was meant to be (`0.29` → 29/100, `2/6` → 1/3),
    not through binary floating point.
  - `verification.recall_cutoff`, the exact empirical operating point for a
    recall (order statistics, ties caught). It returns the positives counted
    and those excluded for having no score.
  - `backtest(..., strict=True)`: the cutoff is chosen on the train only,
    with the strict budget. With no scored train sample it is `inf` and
    `cutoff_from="none"`: the test is never used to choose it.
    `Report.strict` and `Report.budget` say how the cutoff was made.
  - `backtest.eligibility`: strict mode, independent cutoff, test load,
    coverage and the calibration's gates. A check with no result is not a
    pass, and `promotable` is true only when all passed.

- Interval-censored event times (#63):
  - `Event.earliest`, with `at` still the latest instant (the source's
    convention). The IdroGeo landslides with no time, the EFFIS perimeters
    and the FIRMS detections now carry `earliest`: midnight in Rome for
    IdroGeo, in UTC for the others. 23- and 25-hour DST days are kept as
    they are.
  - `label_samples(..., timing="interval")`: a case only when the event
    surely follows the sample within the horizon, with the lead it surely
    had (from `earliest`). A sample whose horizon an event's interval only
    overlaps is `None` with `ambiguous=True`, never a control. The default
    `timing="latest"` is the retrospective convention and is unchanged.
  - `backtest(..., timing=...)`, with `Report.timing` and `Report.ambiguous`.

### Changed

- Not measured is not a loss, nor a quiet case:
  - `paired_auc` and `stratified_auc` leave out `None`, NaN and infinite
    scores; a stratum weighs the pairs it really holds.
  - `Contingency.at` counts such cases in the new field `excluded` instead
    of as not warned.
  - On finite inputs every answer is unchanged.
- `brier` and `reliability_bins` refuse a value outside `[0, 1]` or not
  finite (`ValueError`): it was silently scored.
- `cutoff_at_most`, `cutoff_for_share` and `threshold_for_recall` keep their
  answers, for parity with the results already published. Their docs now say
  where they differ from the strict functions:
  - `round` can exceed the share: six distinct values at 10 % fire one, 16.7 %;
  - the interpolated quantile does not guarantee the recall: events at
    `[0.2, 0.8]` with target 0.9 give 0.26, which catches one of two.

### Changed

- `fwi-chain~=2.2` (was `~=2.1`): 2.2.0 checks the chronology of a walk
  (`walk_chain` refuses repeated or out-of-order days and a start not before
  the first day) and counts elapsed calendar days apart from the days
  advanced. limen-core uses `quantiles`, `percentile` and `node_ceiling`,
  which give the same numbers.

- `icon2i` 0.2.0 (`~=0.2.0`): the `TOT_PREC` file of `model_rain` is checked
  before it is kept (the run asked, the accumulation since the start, the grid
  of ICON-2I, all 73 hours), with a manifest and its SHA-256; a run still being
  written is skipped for the one before; a total that falls by more than the
  rounding of the file is not known (`None` at the cell) instead of 0; 72 hours
  at a cell are read in one pass of the file. `Run.hourly` keeps its signature;
  its answer may now leave out an hour the run does not hold whole.

- `egms-client` 0.13.1 (`~=0.13.1`): a CLMS token endpoint that answers
  with a web page instead of JSON is named for what it is (it refuses the
  request whatever the key), quoting the page's title instead of its HTML
  (egms-client#55). No change to the data or the API limen-core reads.

- `imageserver-export` 0.5.0 (`~=0.5.0`): a reviewed layer catalog
  (`eea_layer`), whose `valid_range` `area_summary` uses when none is
  passed. The `land_cover` reading still passes `[0, 100]` for its
  percentage layers itself (tree cover is not catalogued yet), so its
  numbers do not change.

- `rainfall-thresholds` 0.7.1 (`~=0.7.1`): a threshold refuses non-finite
  numbers. A NaN or infinite rain intensity or duration reaching
  `caine_excess` now raises `ValueError` instead of giving NaN or `+inf`;
  a dry event still scores 0.

### Added

- `limen_core.terrain` (#28): the TWI of a DEM, not only of a point. Pure
  functions over numpy arrays (new extra `dem`, not in the base
  dependencies): `fill_depressions` (Priority-Flood+ε, Barnes et al. 2014:
  pits raised to their spill height, flats tilted by one ulp a step, so
  every cell drains to the edge), `d8_receivers` (steepest of eight
  neighbours, ties in a fixed order), `flow_accumulation`,
  `specific_catchment_area` (D8, contour width = one cell side),
  `slope_deg` (Horn), `twi` (`ln(a / tan β)`; a flat cell is NaN unless
  the caller gives `min_slope_deg`), `value_at` (NaN → `None`). Tested on a
  plane, a V valley, a pit and a flat with known answers.
- `limen_core.susceptibility`: a frequency-ratio model (`frequency_ratio`,
  `frequency_ratio_fit`, `bins`; per class the landslide rate over the
  area's, shrunk to 1 by `prior` rows, score = sum of `ln` ratios, an
  unknown factor adds nothing), `SpatialCV.held_out` (every row as its
  fold scored it) and `block_bootstrap` (an interval for the pooled
  held-out AUC, or for the difference of two models on the same folds, by
  resampling blocks, not cells).
- `benchmarks/susceptibility.py` (the `measure` group): TINITALY 1.1 10 m
  (INGV, CC BY 4.0, tiles downloaded without a key), the IdroGEO 1:100,000
  lithology (WMS, read back by legend colour; "Materiale rimobilitato
  (frane)" read as unknown), the Copernicus HRL, and IFFI polygons of
  IdroGEO open data as the label; the model against S on the same folds.
  First run, Bologna Apennine and foothills (EPSG:32632 650-700 km E,
  4900-4930 km N), 24,000 points every 250 m, 4,059 inside an IFFI
  polygon, blocks of 5 km, 10 folds, one block of buffer, 95 % interval
  over held-out blocks: the model (slope, TWI, lithology) 0.726
  [0.694, 0.757]; S as the engine computes it from the slope and
  `iffi_density_500` (PAI and `litho_weight` not read) 0.669
  [0.627, 0.709], difference +0.057 [+0.024, +0.087]; `iffi_density_500`
  alone 0.718 [0.680, 0.754], difference +0.008 [-0.023, +0.034]. The
  EEA ImageServer answered 503 during the run: imperviousness and tree
  cover were not read. Not wired: the model does not beat the IFFI term it
  would replace, and every municipality of the box is in the "surveyed"
  IFFI stratum, so the "thin" one, where it would matter, is not measured.
  No score changes.

## [0.16.0] - 2026-12-03

### Added

- The seismic factor knows how far to believe its PGA (#27).
  `SeismicHistoryEvent` (and `seismic.Shaking`) gain `sigma_ln_pga`
  (ShakeMap `STDPGA`, ln g), `map_status` (`automatic` until reviewed) and
  `estimated` (no map, a model's PGA: `ingv_shakemap.estimate_pga`), all
  optional; `seismic.shaking_from(origin_time, magnitude, value)` builds a
  `Shaking` from an `ingv_shakemap` `PgaValue`. Two calibration options in
  the landslide `seismic` block, **off by default** (DA TARARE / to
  calibrate: no backtest on EMS mass-movement polygons of earthquake
  activations yet), each a `PgaDiscountBlock` (`sigma_z`,
  `factor_without_sigma`): the PGA counts at `pga · exp(-sigma_z · sigma)`
  (`sigma_z` 1 is the low end of the 68 % range), or at
  `factor_without_sigma` of it without a sigma:
  - `seismic.automatic_maps`: applies to automatic ShakeMaps. Absent: they
    count as reviewed ones, as before.
  - `seismic.estimates`: estimated PGAs count, discounted. Absent: they do
    not count, as before (an event without a map contributed nothing).
  The same PGA feeds E and the rain-threshold reduction (#441). A reviewed
  map, or a PGA that does not say where it comes from, counts as it is: no
  score changes with the default configuration. `seismic.counted_pga`,
  `pga_source`, `strongest_source`, `scoring.seismic_decay.fonte_pga`.
- Where the PGA of E comes from is a signal (`SEISMIC_SIGNALS`), present only
  when E > 0 and the deciding earthquake says it: `mappa_rivista` (True for a
  reviewed ShakeMap, False for an automatic one) and `pga_da_mappa` (False for
  an estimate). Each joins the fallback part of `affidabilita()` with its
  reason. Flags only: with the default configuration an automatic map now
  lowers the reliability of a score whose number does not change.
- `limen_core.motion_benchmark` and `benchmarks/egms_motion.py`: whether the
  as-of motion features of EGMS (`egms_client.asof` before a day,
  `egms_client.analysis.trend_change` fitted on the series before it) tell
  the cells of slow landslides from matched cells without one (#42, in part).
  Cases are the cells inside IFFI polygons of slow movements
  (`SLOW_MOVEMENTS`: scivolamento, espansione, colamento lento, DGPV; or the
  velocity classes InSAR follows, `SLOW_VELOCITIES`) and the cells of dated
  slow landslides; controls are matched by day (`cases.matched_controls`).
  `benchmark` gives the AUC of each feature with a percentile bootstrap
  interval (`bootstrap_auc`), overall and by region, EGMS reliability
  (`reliability_stratum`) and kind of case; `trend_features` refuses a
  breakpoint on or after the day (a leak). Pure and tested with fakes; the
  script is the only part that reads the network. Not run yet: the as-of
  features need the full L3 series, which needs a CLMS key (refused with 403
  since egms-client#55). Nothing reads the `insar_*` fields.

- `limen_core.backtest`, a backtest harness for every engine (#23). A
  `Sample` is one cell at one instant with the engine's inputs and its strata;
  `label_samples` calls it a case when an event hit its cell within the
  horizon (with the lead time), a control when none did, and leaves it out
  when the events come with an observation mask and nobody looked there.
  `time_split` keeps the train before the split and the test after it, never
  at random, and embargoes the train samples whose horizon reaches the test.
  `backtest` chooses the cutoff that warns a fixed share of the train
  (`verification.cutoff_at_most`), and reports the test overall, by lead band
  and by stratum: AUC, hit rate, false alarm ratio, TSS, CSI, alerts per hit,
  discrimination, mean lead, and Brier and reliability bins when the scores
  are probabilities. `check` reads a report against the `BacktestTargets` of
  a calibration file. Strata helpers: `iffi_stratum`, `radar_stratum`,
  `basin_stratum`. Event adapters over records already read (no I/O):
  `landslide_events` (ispra-idrogeo dated landslides set off by rain),
  `ems_events` and `ems_observed` (copernicus-ems observed events and their
  masks), `perimeter_events` and `detection_events` (EFFIS and FIRMS). No
  score changes.
- The IFFI density can be read against how much IFFI surveyed there (#22).
  Under-mapped areas no longer have to look stable just because few
  landslides were recorded:
  - `CellFeatureBundle.iffi_inventario` (`IffiInventario`: `rispetto_italia`,
    the IFFI landslides per km² of P3+P4 hazard land as a share of Italy's,
    judged for a municipality by its province, `None` when not measured; and
    `scarso`, ispra-idrogeo's `Reliability.thin`). Default `None`: not carried.
    `limen_core.iffi.IffiReliability.per_bundle()` builds it, and
    `IffiReliability.rispetto_giudicato` gives the ratio it uses.
  - `StaticBreakdown.iffi_strato` gives every scored cell its stratum, so a
    backtest can report the cells where IFFI is thin separately. The values
    are `"thin"` or `"surveyed"`, computed by `limen_core.backtest.iffi_stratum`
    (`None` without the reliability). `IffiInventario.inventario_scarso` lets
    `iffi_stratum` read it like an `IffiReliability`. `affidabilita()` says when the inventory is thin; its share
    does not change.
  - A new option, `static.iffi_affidabilita` (`attiva`, `riferimento`,
    `minimo`), is **off by default** until a backtest (#23) measures it. When
    on, the density is divided by
    `r = clamp(rispetto_italia / riferimento, minimo, 1)` before saturation,
    and `StaticBreakdown.iffi_correzione` records `r`. Only the `iffi_density`
    term moves. The test calibration ships the block off, with `riferimento: 1.0`
    (Italy's figure) and `minimo: 0.2` (ispra-idrogeo's `THIN`, a ×5 cap),
    both marked DA TARARE.

  Without the reliability, or with the option off, every score is as before.
  Both new keys go into `factors_payload` only when set.

- The landslide trigger reads radar rain against lines fitted on radar rain
  (#25), with rainfall-thresholds 0.7 (lines per rain). Everything comes
  through the bundle:
  - `RainfallSample.rain` (`RainKind`: `"gauges"`, `"radar_sri"`,
    `"merging"`, `"model"`), default `None` = not said, read as before.
    `DynamicInputs` refuses an observed rain (`OBSERVED_RAINS`) after the
    valuation time: a forecast is `"model"`. `RainfallSeries.rains`.
  - When the series has radar (`radar_sri`) or Merging hours (`RADAR_RAINS`),
    the Caine trigger reads each rain apart: for one rain the hours of the
    others are not measured. Radar and Merging hours go against
    `rainfall_thresholds.choose_threshold(area, rain=...)`, the area being
    the region of an AOI named `it-<region>` (`it-liguria` → Liguria), or else
    the macroregion of the calibration; gauges and model rain (the forecast
    after now) keep the Caine curve of the calibration. Every line is lowered
    by a recent earthquake as before. The trigger is the rain furthest above
    its line; `caine_excess` and `evento_pioggia` are that rain's.
  - No single radar factor where a line fitted on that rain exists (radar
    alone: always, Italy, macroregions, Liguria, Trentino-Alto Adige). Merging
    has no fitted line yet: rainfall-thresholds gives the gauge line, marked
    not calibrated, and the new optional `caine.radar_gauge_factor`
    (`{merging: f, radar_sri: f}`, default 1, i.e. the gauge line as it is)
    scales it. The calibration ships no value.
  - `MeteoBreakdown.per_pioggia`: one `InnescoPioggia` per rain (rain, excess,
    line α/β as used, `soglia_fonte` `"caine"` or `"rainfall-thresholds"`,
    area, `soglia_tarata`, `radar_gauge_factor`, rainfall-thresholds'
    `motivi`, its `evento_pioggia`). In `factors_payload` only when present;
    `from_factors` restores its tuples. `affidabilita()` names a line not
    calibrated on that rain.
  - `landslide.assess(rain=...)`: the rain the source measures, passed to
    rainfall-thresholds, which refuses a line fitted on another rain unless
    `radar_gauge_factor` bridges a gauge line.
  - `scoring.caine.compute_against`, `evento_contro` and `soglia`: the same
    computations against a line given as it is.

  A series without radar or Merging hours scores exactly as before (no
  label, `model` or `gauges`). The relative cumulata (`cumulata`), the rain
  floor and rain-on-snow still read every hour of the series, whatever its
  rain.

- One flood model, and how far GloFAS can be trusted on a river (#26). Three
  calibration options, all **off by default** (no backtest yet, #23: every
  number is DA TARARE / to calibrate):
  - `flood_forecast.h_source` (landslide YAML, default `formula`): with
    `flood_engine` the landslide H uplift reads the score of
    `FloodScoringEngine` on the same bundle instead of its own sigmoids,
    `bonus = hazard_uplift · max(flood_score, flood_hazard_norm · coastal)`
    (`scoring.flood_forecast.flood_engine_bonus`); H stays 0 without the
    ISPRA class. `MultiFactorScoringEngine(..., flood_engine=...)` takes the
    flood engine, or loads it from the calibration folder on first use.
  - `fluvial.ensemble` (flood YAML: `min_share`, `min_runs`,
    `held_back_factor`): when `limen_core.flood.hold_back` says
    `few_members` or `first_run` (unknown included), the fluvial trigger is
    multiplied by `held_back_factor`. Signal `accordo_ensemble`.
  - `fluvial.small_rivers` (flood YAML: `blind_sizes`, e.g. `[small]`): on a
    river of a blind size, or with no river within reach, the fluvial
    trigger is 0 and the score is the pluvial/radar path's. Signal
    `fiume_visibile` (False also when the size is not known; then nothing is
    routed).
  The inputs are new optional fields of `DynamicInputs`:
  `river_members_share`, `river_runs_in_a_row`, `river_size` (from
  `flood.fluvial_evidence`). `FloodBreakdown` gains `fluvial_unweighted`,
  `fluvial_hold_back` and `segnali_fiume`, `None` and out of the payload
  while both blocks are off, so rows, signals and reliability stay as before.

- Static layers of a cell (#28, in part). `StaticFactors` gains
  `tree_cover_norm` (HRL Tree Cover Density, 0-1), `lithology_class` (a class
  of ISPRA's 1:100,000 lithological map) and `layer_sources`, the
  `LayerSource` (layer and edition year) each value was read from; every new
  field is optional, `None` = unknown, never 0. `limen_core.static_layers`
  turns what the libraries answer into those fields, pure functions:
  `from_point_hazard` (slope and lithology of an `ispra_idrogeo`
  `PointHazard`, layers `idrogeo:slope10` and `idrogeo:idrogeo_litologia_100k`,
  `-9999` at sea is unknown), `from_land_cover` (the `land_cover` reading of
  `evidence`, through imageserver-export: a percentage to a share, the
  sentinels above 100 unknown, the edition kept), `twi` (`ln(a / tan β)`
  from a specific catchment area the caller brings from a DEM; `None` on flat
  ground), `lithology_class` (the 19 classes of the layer's legend, by code,
  Italian or English title) and `with_layers`.
- `StaticBreakdown.strati_ignoti` and `STATIC_LAYERS`: the layers (`slope`,
  `twi`, `lithology_class`, `imperviousness`, `tree_cover`) the cell does not
  have. Reported only: S, the score and `affidabilita()` do not move (the
  payload of a row without it keeps its keys).
- `limen_core.susceptibility.spatial_cv`: cross-validation of a
  susceptibility model by blocks of space (blocks dealt to folds with a seed,
  an optional buffer of blocks kept out of training), with the AUC of
  `limen_core.verification` per fold and pooled; `fixed(score)` runs the model
  in place on the same folds. The function only: no model is validated here,
  and `iffi_density` stays in S with its weight until one is.

### Changed

- The pluvial flood trigger is documented as what it is: a linear ramp on the
  rain accumulated over the window (72 h), not an intensity-duration curve
  (`scoring/flood/trigger.py`, `PluvialBlock`). No code change.

### Fixed

- `flood_forecast_bonus` treated a reading of 0.0 as missing (#26):
  `if rain_72h_mm` / `if river_discharge_ratio` are now `is not None`. A dry
  forecast or a dry river now goes through its sigmoid like 0.1 mm did, so
  **a landslide score with H changes when its rain or discharge reading is
  exactly 0.0** (only then: `None` still counts 0, every other value is as
  before). Example with the reference calibration (`hazard_uplift` 0.5,
  `italy_default` centre 90 mm / steepness 35, discharge centre 2.0 /
  steepness 0.8, `w_H` 0.03): ISPRA hazard 0.5, rain 0.0 and ratio 0.0 →
  bonus `0.5 · 0.5 · sigmoid(−2.5)` = 0.0190 (was 0), H 0.500 → 0.519, score
  +0.00057; rain 0.0 alone → bonus 0.0178, score +0.00053. A class can move
  only for a score within that of a cutoff.

- `docs/weights.md`: every weight of the calibration files (#24), with its
  value, its status (*measured*, *by construction*, *off*, *to calibrate*),
  its source and its date. Only the lithology class weights (limen#471) and
  four CORINE fuel weights (limen#295) are measured; conifers are the
  reference fuel by construction; `susc_ispra` is off; every other weight is
  *to calibrate*. `tests/test_weight_sources.py` fails when a weight of a
  calibration file has no row, when a row's value differs from the file, or
  when a row names a weight that is gone. No score changes.

- The comment of `w_H` in the test calibration said "always 0 in V1" next to
  0.03: H is the ISPRA hydraulic hazard of the cell plus the flood forecast
  bonus.

## [0.15.0] - 2026-12-03

### Added

- The landslide score says when its inputs are missing (#19). The numbers do
  not move -- a fully measured cell scores bit for bit as before, and so does
  a cell with missing inputs (a rain not read still counts 0, an API or a soil
  moisture not read the neutral 0.5, a static term without its layer 0) --
  but the breakdown now says which of them are placeholders:
  - `ComponentBreakdown.segnali()` is `{"pioggia", "api", "umidita_suolo"}`,
    each `True` when it arrived (a sensor that replaced an input measured it),
    and `measured()` is `False` when the rain did not arrive (no series, or
    every hour `None`);
  - `StaticBreakdown.ignoti` names the static terms whose input the cell does
    not have: their 0 is "unknown", not "measured low";
  - `HazardBreakdown.affidabilita()` returns a `limen_common.Reliability`: the
    share of the signals that arrived, the reasons naming the ones that did
    not, not measured when `measured()` is false. For landslides it joins
    the day's signals and the static terms with `weakest`. `None` for a row
    that did not record its signals.
- `RainfallSample.precipitation_mm` accepts `None`, an hour not measured. The
  event reconstruction keeps it inside the event, as rainfall-thresholds does
  (a gap does not split an event; zeros do), and `EventoPioggia` says
  `ore_non_misurate` and `bordi_non_misurati` (an unmeasured hour within the
  dry break around the event), with `al_minimo` when its total is a lower
  bound. `RainfallSeries.measured` and `RainfallSeries.unmeasured_hours`.
- `limen_core.evidence.gather_report`: the evidence and the readings that
  failed, each a `MissingReading` with why (`unknown_reading`,
  `budget_spent`, `timeout`, `not_configured`, `failed`). `render(evidence,
  missing)` lists them as not read. `gather` keeps its signature.
- Every landslide fallback is a signal (#21), in `ComponentBreakdown.segnali()`
  and `LANDSLIDE_FALLBACKS`; like every signal, `True` is the real thing and
  `False` the fallback:
  - `soglia_regionale`: `False` when the Caine curve is the national
    `italy_default` (an AOI without a macroregion, an unknown macroregion
    name, or `italy_default` itself), or when `flood_forecast` has no block
    for the region;
  - `pai`: `False` when the cell has no PAI class (its term counts 0), read
    from `StaticBreakdown.ignoti`;
  - `pericolo_idraulico`: `False` when the ISPRA flood hazard class is
    unknown (H counts 0).
  Each one lowers `affidabilita()`: a third part (`soglia_regionale`,
  `pericolo_idraulico`) joined with `weakest`, the PAI in the static part,
  each with its reason. No number changes (pinned in the tests);
  `measured()` stays about the rain. `scoring.caine.curva_regionale` says
  whether a macroregion has a curve of its own.
- Tests for `flood_forecast_bonus` (the H uplift of the landslide engine),
  the flood engine's `rarity_trigger` and its nowcast merge.

### Changed

- The landslide `factors` payload keeps its top-level keys; inside it,
  `meteo_terms.segnali`, `static_terms.ignoti` and the two new keys of
  `meteo_terms.evento_pioggia` are written by the engine. All are additive:
  a row written before reads back as before (no signals, measured), and a
  breakdown built without them writes the same payload as before.
  `ComponentBreakdown.from_factors` turns the JSON lists of
  `measured_overrides` and `ignoti` back into tuples.
- `limen-common~=0.1` is now a direct dependency (it was only reached through
  the libraries). `verification.quantile` is a thin alias of
  `limen_common.stats.quantile` (linear interpolation, numpy's default): same
  name, same results on finite values, and still a `ValueError` on no values
  or a `q` outside [0, 1] (#30). Two changes of behaviour: a `NaN` is now left
  out instead of being sorted in, so a list of only `NaN` raises
  `ValueError("no values")`; an infinite value raises `ValueError` (an error
  upstream, not a measurement). `threshold_for_recall` follows.
  limen-core keeps no copy of the EFFIS danger classes (the wildfire engine
  uses its own regional classes and a calibrated `very_high.fwi_min`), so
  `limen_common.danger` has nothing to replace here; `Reliability` is left to
  #19/#21.

### Fixed

- The review defects of #29. `_sigmoid`, `_clamp01` and the post-fire bell
  are written once, in the private `limen_core._numeric`, instead of in
  `seismic`, `scoring.flood_forecast`, `scoring.kinematic`, `scoring.engine`,
  `scoring.api` (an unused copy, removed), `post_fire` and
  `cascades.rules`. Same expressions, same bits: a test checks them against
  the old copies on thousands of seeded inputs. One edge differs: the
  kinematic copy of `_clamp01` let `NaN` through, the shared one (the
  engine's) gives 0, so a `NaN` velocity or acceleration now yields `K = 0`
  instead of `NaN`; no finite input changes.
- README: the dependency pins match `pyproject.toml` (`fwi-chain` 2.1, was
  written 1.3). "Calibration is not shipped" now names the defaults that
  exist on purpose: the alert-priority `exposure` block, whose defaults the
  hazard files rely on (flood and wildfire list only some terms), the
  cascades' `multi_hazard_bump` and the fluvial `reference_percentile` and
  `reference_window_days`. No value limen reads changes.
- `compute_caine(as_of_window=...)` says why the engine does not pass it:
  the calibration has no value for it, and any window would change the score
  of a long series.

- Measured-sensor overrides normalise each reading against its own scale
  (#20), declared with its unit in a new optional `sensor_scales` block of
  `landslide.yaml`:
  - **Rain** (`sensor.rainfall_mm`, `unit: mm`): the reading of one bucket of
    `bucket_hours` (1, the `sensor_features_hourly` bucket) is read as an event
    of that duration and compared with the cell's Caine curve
    (`caine.macroregions`, ITALICA T5, with the post-earthquake reduction),
    exactly like the modelled rain. Before, it was divided by `min_event_mm`
    and saturated at 2 mm. **Behaviour change**, `caine_norm` for a 1-hour
    reading on `italy_default` (α 7.193 mm/h): 2 mm 1.0 → 0.0, 20 mm
    1.0 → 0.444, 80 mm 1.0 → 1.0 (1.05 decades over the curve).
  - **Pore pressure** (`sensor.pore_pressure_kpa`, `unit: kPa`): divided by
    `scale_kpa`, no longer by `api.sigmoid_sigma_mm` (a millimetre of rain).
    `scale_kpa: 60` is the number the engine already used, kept so scores do
    not move (5 kPa 0.083, 50 kPa 0.833, before and after) and marked **to
    calibrate**: it has no source. A change to σ_API no longer moves it.
  - Without `sensor_scales` the engine keeps the old arithmetic: a calibration
    folder must add the block to get the fix.
- The two `0.8` of the kinematic component (K under the Fukuzono
  inverse-velocity alarm, and the floor of K under hard escalation) are
  `kinematic.inverse_velocity_boost` and `kinematic.hard_escalation_floor`,
  defaulting to 0.8: no score moves. Marked **to calibrate** in the YAML: no
  source supports 0.8.

## [0.14.0] - 2026-12-03

### Added

- `model_rain`, a reading of `limen_core.evidence` through
  [icon2i](https://github.com/agent-engineering-studio/icon2i) `~=0.1.0` (in
  the `evidence` extra): the rain the weather model ICON-2I of the Agenzia
  ItaliaMeteo forecasts at a cell for the `hours` (24) after the time of the
  assessment, from the newest run on MeteoHub: the total, the wettest hour and
  when, the run, `"kind": "forecast"`. `total_mm` is `None` when the run covers
  none of the hours or the cell is outside its grid, never 0; a dry day has no
  wettest hour. The run is downloaded once (about 80 MB, no key) and shared by
  the cells of a call. `DEFAULT_PLAN` asks it for the first three cells of
  `landslide` and `flood`, next to `radar_rain`: the rain that fell, and the
  rain to come.

### Changed

- `dpc-radar[facts]~=0.9.0` (was `~=0.8.0`), extra `evidence`: 0.9.0 moves
  onto `limen-common` (shared retry policy with `Retry-After` and a 30 s cap,
  `DPC_RADAR_DATA_DIR`), says which hours of the «Merging» archive were
  imputed (`hourly_series`) and dates the bias map. `Facts.rain_at` and
  `storm_now`, which the readings use, are unchanged.

## [0.13.2] - 2026-12-03

### Changed

- `copernicus-ems[geo]~=0.14.0` (was `~=0.13.0`): 0.14.0 is built on
  limen-common (a 500 is now retried, `Retry-After` honoured), reads
  observed events for every hazard with the same masks (`hazard="fire"` for
  burnt areas, beside `flood`, `landslide`, `all`) and says what the
  catalogue leaves out. `flood_activation_summary` takes `hazard="fire"`;
  every answer of the EMS readings carries `coverage_start`, and
  `flood_water_over_place` a `status` (`affected`, `observed_not_affected`,
  `not_observed`). Nothing limen-core reads changed.

## [0.13.1] - 2026-12-03

### Changed

- `firms-client~=0.13.0` (was `~=0.12.0`) in the `evidence` extra. The
  `fires_in_area` reading calls `firms_client.answers.fires_in_area` as
  before: its signature did not change. What changes underneath, from the
  firms-client 0.13.0 changelog: `select()` drops detections within 8 km of
  an active volcano (Etna and Stromboli in Italy), so the fires and events
  near them are fewer; the crop-burning rules are new defaults, validated
  against EFFIS burnt areas; the MAP_KEY never appears in a message or a log.

## [0.13.0] - 2026-12-03

### Added

- `land_cover`, a reading of `limen_core.evidence` through
  [imageserver-export](https://github.com/agent-engineering-studio/imageserver-export)
  `~=0.4.0` (in the `evidence` extra): the mean, range and valid share of a
  Copernicus Land layer in the box of `radius_m` (500) around a cell, at
  20 m, with the layer's `edition` (its reference year, 2018) so a 2018 map
  is never read as today's. `mean` is `None` where no pixel holds data (the
  sea), never 0. Percentage layers (imperviousness, tree cover) are read
  with `valid_range` 0-100, so the 254/255 sentinels stay out of the mean.
  `DEFAULT_PLAN` asks it for the first three cells: imperviousness for
  `flood` (the soil that makes the same rain run off), tree cover for
  `wildfire` (the fuel). It does not enter any score: that is #28, after a
  validation on held-out areas.

### Changed

- `glofas-ewds~=0.6.0` (was `~=0.5.0`): 0.6.0 moves onto limen-common (a
  shared retry policy, `GLOFAS_EWDS_DATA_DIR`, `Trust.common()`) and adds
  `glofas_ewds.skill`, the forecast skill by lead time from the reforecasts;
  `Store`, `local.data_folder` and `Facts`, what limen-core reads, behave as
  before.

## [0.12.1] - 2026-12-03

### Changed

- `egms-client[raster,tables]~=0.13.0` (was `~=0.12.0`), extras `evidence`
  and `measure`: 0.13.0 moves onto `limen-common` (shared retry policy with
  `Retry-After` and a 30 s cap, the same statuses as before; the schema
  `opendata-record/v2` from limen-common; `Reliability.common()`). Its data
  folder is now `EGMS_CLIENT_DATA_DIR`, then the old `EGMS_DATA_DIR`, then
  `$DATA_ROOT/egms-client`, then the user cache; the docs and the message of
  `ground_motion_before` say the new name. The readings `ground_motion` and
  `ground_motion_before` are unchanged.
- `fwi-chain~=2.1` (was `~=2.0`): 2.1.0 adds DC overwintering, counts the days
  skipped inside a chain and is built on limen-common (its one dependency,
  with none of its own). `quantiles`, `percentile` and `node_ceiling`, which
  limen-core uses, give the same numbers; a `NaN` is now left out of
  `quantiles` instead of being sorted in.

## [0.12.0] - 2026-12-03

### Changed

- `rainfall-thresholds~=0.7.0` (was `~=0.6.0`). Its checker is now the shared
  one of limen-common, so the `Misquote` that `check_rain_text` returns (and
  `limen_core.rain_grounding` re-exports) has the shared fields: `said`,
  `fault`, `unit`, `key`, `fact` in place of `text`, `unit`, `fault`,
  `nearest`. `ITALICA_T5`, `threshold_for`, the events and `auc` that
  limen-core uses are unchanged; 0.7 adds lines per rain and region and a
  T1-T50 ladder (`choose_threshold`), not used here yet.

## [0.11.3] - 2026-12-03

### Changed

- `ingv-shakemap~=0.6.0` (was `~=0.5.0`): 0.6.0 moves onto `limen-common`
  (shared retry policy with `Retry-After` and a 60 s cap, the shared
  `ITALY` box, `INGV_SHAKEMAP_DATA_DIR`) and adds `sample_pga` (sigma and
  map status per point) and `estimate_pga` (Bindi et al. 2011 when there is
  no ShakeMap, `estimated=True`). `Facts.history`, the only part limen-core
  uses, is unchanged.

## [0.11.2] - 2026-12-03

### Changed

- `effis-client~=0.5.0` (was `~=0.4.0`), extra `evidence`: the `fire_danger`
  reading (`effis_client.Facts.danger`) now carries `issued_at` and
  `lead_days` on every day, writes the danger class in lower case
  (`"very high"`, from limen-common) and retries 429/5xx. The reading passes
  the answer through unchanged; nothing else limen-core uses changed.

## [0.11.1] - 2026-12-01

### Changed

- `dpc-radar[facts]~=0.8.0` (was `~=0.7.0`): 0.8.0 adds `dpc_radar.irene`, the
  optional IRENE engine; nothing limen-core uses changed.

## [0.11.0] - 2026-11-30

### Added

- Two cutoffs at an alert budget in `limen_core.verification`, moved from
  Limen's backtest with the same answers (numbers already published depend
  on them):
  - `cutoff_for_share(values, share) -> tuple[float, float]` (Limen's
    `_soglia_a_carico`): the k-th highest value,
    `k = max(1, round(share * n))`, and the share that really fires; a tie
    may exceed the share, zero never fires, no values give `(inf, 0.0)`;
  - `cutoff_at_most(rows, share) -> float` (Limen's `_soglia_quota`): the
    cutoff that fires *at most* the share of all the values of `rows` (one
    piece per hour, read as one with `heapq.nlargest`); on a tie at the
    k-th value it rises to the next distinct value (Limen #483); a share
    that rounds to nothing, or a cutoff of zero, gives `inf`.
  Neither is `rainfall_thresholds.measure.cutoff_at_budget`, which keeps
  the k-th value (as `cutoff_for_share` does) but drops `None`/NaN, checks
  the budget and returns no share.

## [0.10.0] - 2026-11-29

### Added

- Three readings in `limen_core.evidence`, each in `READINGS` and callable
  one by one (an `Evidence`, its failure raised, through the new
  `read_one(name, ask)`):
  - `ground_motion_before(lon, lat, day, *, window_days=180, min_points=5,
    min_acquisitions=10, min_history_days=365, z=2.0, component="U",
    release=None, include_day=False, directory=None)` (egms-client
    `asof`): what the EGMS L3 series of the 1 km cell around a point said
    before a day (`velocity_before`, `velocity_long`, `change`,
    `change_z`, `share_changed`, the counts, `reasons`), nothing on or
    after the day read. Offline, from the tile's CSV with its series on
    disk (`egms init ... --keep tiff --keep csv`); without it,
    `SourceNotConfiguredError` says how to fetch it. The minimums are
    limen-core's conservative defaults (`MOTION_*`), not calibrated, and
    every answer carries `MOTION_NOTE`: a measure, not a verdict;
  - `flood_activation_summary(code, *, hazard="flood")` (copernicus-ems
    `activation_summary`): one activation per product and per AOI;
  - `flood_water_over_place(code, place)` and
    `flood_water_around(code, lon, lat, radius_km)` (copernicus-ems
    `water_over_a_place`): the water one activation observed over a
    GeoJSON place, or over the `circle(lon, lat, radius_km)` around a point
    (at most `MAX_RADIUS_KM`, 50).
- A client factory `egms_tables`: the folder of the EGMS tables
  (egms-client's `default_directory`).

### Changed

- The `evidence` extra installs `egms-client[raster,tables]~=0.12.0`
  (pandas and pyarrow, for the series).
- `DEFAULT_PLAN` is unchanged: the new readings need a day inside the EGMS
  release and a heavy table, or an activation code.

## [0.9.0] - 2026-11-29

### Added

- `limen_core.iffi`, moved from Limen (`limen.core.affidabilita_iffi`): how
  far to trust the IFFI inventory in a municipality or a region, read from
  the table of `ispra_idrogeo.reliability`. `iffi_reliability(level, code)`
  gives an `IffiReliability` or `None`; `NOT_MEASURED_IT` and the `Level`
  type come with it. The field names of the model stay in Italian
  (`livello`, `codice`, `frane`, `lettura`, `lettura_en`, `fonte`, ...):
  they are the JSON contract of Limen's API, its frontend, its prompts and
  its grounding rules.
- `limen_core.idrogeo_grounding`, moved from Limen
  (`limen.core.grounding_idrogeo`): `source_of(response)`,
  `unsupported_numbers(text, facts, question="")`,
  `misattributed_numbers(text, facts)` and `LIMEN_RULES`, which go before
  the library's `RULES`; `Misquote` is re-exported.
- `limen_core.rain_grounding.check_rain_text(text, facts, question=)`: the
  check of `rainfall_thresholds.check`, so that an agent reaches the
  grounding of rain and of IdroGEO through limen-core alone.
- New extra `idrogeo` (`ispra-idrogeo~=0.17.0`), needed by `iffi` and
  `idrogeo_grounding`; `evidence` includes it.

## [0.8.0] - 2026-11-29

### Added

- Three readings in `limen_core.evidence`:
  - `river_discharge` (glofas-ewds): the GloFAS place stored nearest a cell,
    within `within_km` (10), with its river and trust, the last day of
    discharge and the forecast peak (`Facts.summary`, without the
    day-by-day table). Read from the store on disk, no network;
  - `flood_activations` (copernicus-ems): the Copernicus EMS Rapid Mapping
    activations of a country (`Italy`) in the `Flood` and `Storm`
    categories over the last `days` (30), at most `limit` (5). The list
    has no geometry: it is by country, not by box;
  - `ground_motion` (egms-client): the EGMS Ortho L3 velocity of the 100 m
    cell at a point, `component` `U` (vertical) or `E`, with its
    reliability. Needs a CLMS service key (`EGMS_SERVICE_KEY` or
    `EGMS_SERVICE_KEY_FILE`).
- `SourceNotConfiguredError`: what a reading raises when the machine lacks
  what the source needs (a key that is not set, a GloFAS store with no
  places). Such a reading is left out, as a source that is down.
- The `evidence` extra installs `glofas-ewds~=0.5.0`,
  `copernicus-ems[geo]~=0.13.0` and `egms-client[raster]~=0.12.0`.

### Changed

- `DEFAULT_PLAN`: a flood also reads `river_discharge` (3 cells) and
  `flood_activations` (the area); a landslide also reads `ground_motion`
  (1 cell, vertical).

## [0.7.0] - 2026-11-29

### Added

- `limen_core.evidence`, which reads what the libraries say about the cells
  ranked first, through their Python functions (the libraries no longer have
  MCP servers):
  - `plan(hazard, cells, at=, bbox=)` gives the readings of a hazard,
    following `DEFAULT_PLAN`;
  - `gather(asks, timeout_s=, budget_s=)` runs them concurrently. A source
    that fails or is slow is logged and left out;
  - `render(evidence)` turns the result into a block for a model, labelled
    as data and not as instructions.

  The readings: `radar_rain`, `radar_storms` (dpc-radar), `landslides_near`
  (ispra-idrogeo), `earthquakes` (ingv-shakemap), `fire_danger`
  (effis-client) and `fires_in_area` (firms-client). New extra: `evidence`.

### Changed

- rainfall-thresholds `~=0.6.0` and fwi-chain `~=2.0`: the releases without
  MCP servers, with the same functions used here.
- The `measure` group uses egms-client 0.12.0 and ispra-idrogeo 0.17.0 from
  PyPI, no longer a branch.

## [0.6.0] - 2026-11-28

### Added

- `verification`: the measures Limen kept a copy of in each backtest and
  measure, once, in plain Python (no numpy, no scikit-learn).
  - Separation: `auc` (Mann-Whitney, ties half; `None`, NaN and infinite
    scores left out), `auc_of` (scores and labels), `paired_auc` (each case
    against its own controls), `stratified_auc` (weighted by the pairs of each
    stratum).
  - `Contingency` at a threshold, with `hit_rate`, `false_alarm_ratio`,
    `specificity`, `tss` and `csi`; `threshold_for_recall`; `quantile`
    (linear, numpy's default).
  - Calibration: `brier`, `reliability_bins`.
  - Lead time: `mean_lead_hours`; `event_outcome` and
    `lead_above_background`, the rules of Limen's daily check of the events
    (ahead, same time, missed, not verifiable, judged against the background
    class of the place), on a typed `EventRecord` with reason codes in place
    of Limen's Italian sentences.
  - Checked against a frozen copy of Limen's functions on 300 seeded inputs
    each, and 2,000 for the event outcome. One deliberate difference: a rate
    with an empty denominator is `None`, where Limen wrote 0.0.

## [0.5.0] - 2026-11-28

### Added

- `wildfire.latest_fire`: when each cell of a grid last burnt and how hard,
  `{cell: (months_since_fire, severity)}`, from the perimeters that touch it
  and the confirmed days of FIRMS detections. The rule of Limen's
  `fire_check` (the decision after its query; the spatial join stays in SQL):
  the newest source wins, a day counts only with `min_hotspots` detections
  over the region, the severity only when a perimeter is the newest fire, a
  cell older than `window_months_max` is left out. Checked against a frozen
  copy of Limen's query and loop on 300 random grids. One deliberate
  difference: of two perimeters of the same newest day the denser is read,
  where Limen's SQL took either.
- `wildfire.DAYS_PER_MONTH` (30).

## [0.4.1] - 2026-11-28

The first release on PyPI: `pip install limen-core`. The code is that of 0.4.0.

### Added

- A documentation site (Zensical, `make docs`): the README as the guide, one
  reference page per join and per engine from the docstrings, the changelog;
  `llms.txt`, `llms-full.txt` and the agent skill (`skills/limen-core`) built
  with it. Published to GitHub Pages from main by `.github/workflows/docs.yml`.
- `publiccode.yml` for the catalogue of Developers Italia, checked in CI;
  `SECURITY.md`; `CONTRIBUTING.md`; the `release.yml` workflow (trusted
  publishing to PyPI).

## [0.4.0] - 2026-11-28

### Added

- `limen_core.landslide`: `rain_before`, `assess`, `lowered` and `last_hour`.
  The landslide join for one place and one instant: the hours of rain of any
  `RainSource` that ended by the instant, the event against the threshold of
  the place lowered after an earthquake and scaled for radar rain. An hour
  that ends after the instant is never read.
- `limen_core.wildfire`: `seen_inside`, `seen_inside_all`, `contains`,
  `detection_of`, `perimeter_of`, with `Detection`, `Perimeter` and `FireSeen`.
  The wildfire join: the fires FIRMS saw inside an EFFIS perimeter around its
  day, their total power and the power per hectare, which `post_fire` turns
  into a severity. Limen's rule (its `fire_events_repo` SQL): vegetation fires
  with a power, within `window_days` of the fire's date, inside or on the edge.
  Not measured stays `None`; two EFFIS layers are never mixed; no geometry
  library (checked against shapely in the tests, which is a test dependency).
- `limen_core.flood`: `fluvial_evidence`, `hold_back` and `observed`, with
  `FluvialEvidence`. The flood join: a forecast river peak with its
  credibility and the trust of its river (glofas-ewds), the reasons not to let
  the fluvial branch speak alone (too few members, a first run, a river too
  small to see a flash flood: every limit the caller's), and what the
  satellite says of a place afterwards (copernicus-ems): `flooded`, `dry`, or
  `not_observed` when too little of it was looked at.

## [0.3.0] - 2026-11-28

### Added

- `limen_core.cases`: `cell_at`, `around`, `matched_controls` and
  `compare_scores`, with `CellBox` and `Separation`. The rows of a measure:
  cells with a landslide against cells without one, read as of the same days.
- `tools/measure_motion_asof.py` and the dependency group `measure`: does the
  ground motion of EGMS read before a dated landslide tell its cell from the
  others? It needs the full L3 series of the tiles, and egms-client from its
  branch `feat/motion-as-of` until that is released.

### Changed

- Five moved modules call their twin instead of carrying their own copy, with
  the same names, signatures and messages: `scoring.api` calls
  `rainfall_thresholds` (`api_kohler_linsley`, `api_factor`),
  `scoring.seismic_decay` calls `limen_core.seismic`, `scoring.post_fire` calls
  `limen_core.post_fire`, `scoring.wildfire.confronto` calls
  `limen_core.agreement`, and `scoring.wildfire.climatology` calls
  `fwi_chain.climatology`. Limen's tests of those modules pass unchanged.
- It now depends on `fwi-chain` 1.3 too.

## [0.2.0] - 2026-11-28

### Added

- The scoring engines of Limen, moved as they are from Limen at 9fbdd2d with
  the tests they had (187 tests): `limen_core.models`, `limen_core.scoring`
  (the landslide, flood and wildfire engines, their factors, the calibration
  schema) and `limen_core.cascades`. Same code, same numbers.
- `limen_core.calibration`: `use(folder)`, `directory()`, `hazard_file(name)`,
  `clear()`, and the environment variable `LIMEN_CALIBRATION_DIR`. The package
  ships no calibration: the application names the folder of its YAML files.
- Tests that the moved `scoring.seismic_decay` and `scoring.wildfire.confronto`
  give the same numbers as `seismic` and `agreement`.

### Changed

- It now depends on pydantic, PyYAML and `rainfall-thresholds` 0.5.
- `DEFAULT_THRESHOLDS_PATH` (in `scoring` and `scoring.regional_thresholds`) is
  resolved when it is read, not when the module is imported: the folder is
  known only after the application has named it.

### Not moved

- `scoring.registry`, `scoring.resolver` and `scoring.ml_engine`: they read
  Limen's settings, its model registry and its training code. They stay in
  Limen.

## [0.1.0] - 2026-11-28

### Added

- `limen_core.seismic`: `decayed_pga`, `seismic_factor`, `seismic` and
  `rain_threshold_reduction`, with `Shaking`, `SeismicParams` and
  `ThresholdMemory`. From Limen's `core/scoring/seismic_decay.py`.
- `limen_core.post_fire`: `frp_density`, `frp_severity`, `severity_multiplier`
  and `post_fire_factor`, with `PostFireParams`. From Limen's
  `core/scoring/post_fire.py`; `frp_density` is the division Limen did in SQL.
- `limen_core.agreement`: `pair`, `compare`, `pearson` and `bands`, with
  `Agreement`. From Limen's `core/scoring/wildfire/confronto.py`; the classes
  are the caller's (`classify`), no longer Limen's cutoffs.
- Parity tests against Limen's code at 952edd2, frozen in
  `tests/limen_reference.py`: equal on hundreds of seeded inputs.

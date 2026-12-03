# Where every weight comes from

Every weight of the calibration files, with its value and where it comes
from: a paper, a backtest run or a measurement, with its date. A weight with
none is marked **to calibrate**: it is a choice that still works, not a
fact, and the backtest harness (#23) is what will fit
it. Nothing here is a citation that cannot be checked: the sources are the
measurements written in the calibration files themselves, by the issue of
Limen that made them (`limen#471` is issue 471 of Limen, the application).

The package ships no calibration ([Calibration](api/calibration.md)): the
files described here are the ones the tests read, `tests/calibration`,
copied from Limen.

**What counts as a weight.** A number that sets how much a term counts in a
score: every number under a `weights` block, every key named `weight`, the
lithology class weights of the landslide static term, the CORINE fuel weights
of the wildfire score, and `flood_forecast.hazard_uplift` (the share a
forecast flood adds to H). Thresholds, saturations, class cutoffs and the
exposure of an alert (which does not enter the score) are not weights.

**The status.**

- *measured*: fitted or checked on events, the source says how and on what;
- *by construction*: the value is fixed by what the score must mean;
- *off*: the term is switched off, and the source says why;
- *to calibrate*: no source.

`tests/test_weight_sources.py` reads every calibration file and fails when a
weight has no row here, when a row has a different value from the file, or
when a row names a weight that is gone. A new weight lands with its row:
**to calibrate** unless there is a source to point to.

| File | Weight | Value | Status | Source | Date |
| --- | --- | --- | --- | --- | --- |
| landslide.yaml | `weights.static` | 0.35 | to calibrate | w_S. No source. The five sum to 1 (`TopWeights`). | — |
| landslide.yaml | `weights.meteo` | 0.4 | to calibrate | w_M. No source. The five sum to 1 (`TopWeights`). | — |
| landslide.yaml | `weights.seismic` | 0.15 | to calibrate | w_E. No source. The five sum to 1 (`TopWeights`). | — |
| landslide.yaml | `weights.fire` | 0.07 | to calibrate | w_F. No source. The five sum to 1 (`TopWeights`). | — |
| landslide.yaml | `weights.hydrology` | 0.03 | to calibrate | w_H. No source. H is the ISPRA hydraulic hazard of the cell (`flood_hazard_norm`, 0 where missing) plus the `flood_forecast` bonus: it is not 0 in V1. | — |
| landslide.yaml | `static.weights.susc_ispra` | 0 | off | ISPRA susceptibility is not served by GeoServer: the term is switched off and its former 0.30 spread over IFFI, slope and PAI (comment in the file). | — |
| landslide.yaml | `static.weights.iffi_density` | 0.375 | to calibrate | No source. Rescaled proportionally when `susc_ispra` was switched off (comment in the file). | — |
| landslide.yaml | `static.weights.slope` | 0.3 | to calibrate | No source. Rescaled proportionally when `susc_ispra` was switched off (comment in the file). | — |
| landslide.yaml | `static.weights.pai` | 0.225 | to calibrate | No source. Rescaled proportionally when `susc_ispra` was switched off (comment in the file). | — |
| landslide.yaml | `static.weights.litho_weight` | 0.1 | to calibrate | No source for the share. The class weights below were measured (limen#471); this share was not. | — |
| landslide.yaml | `static.lithology.default` | 0.5 | measured | Measured, limen#471: 311,874 cells, 4,873 dated landslides. AUC of S on the dated landslides 0.729 with these weights, 0.728 with every class at 0.5, 0.725 with weights from the frequency ratio: no variant improves S, so the values in use were kept. The frequency ratio of each class is written next to it in the file. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Argille` | 0.85 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Unita' prevalentemente flyschoidi, torbidi` | 0.8 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Argilloscisti` | 0.75 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Marne e marne calcaree` | 0.7 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Sabbie e conglomerati` | 0.65 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Alluvioni e terreni misti` | 0.55 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Calcari e dolomie` | 0.3 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Calcari detritici ed organogeni tipo panchina` | 0.3 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Complessi sedimentari caotici` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Gessoso-solfifera, evaporiti` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Conglomerati, brecce e depositi clastici` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Metamorfiti di vario grado` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Formazioni prevalentemente arenacee` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Metamorfiti di medio grado` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Depositi glaciali` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Ofioliti e pietre verdi` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Metamorfiti di basso grado` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Metamorfiti di alto grado` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Travertini` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Rocce intrusive` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Laghi e ghiacciai` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Lave, piroclastiti ed ignimbriti` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `static.lithology.classes.Depositi eolici` | 0.5 | measured | limen#471, as `static.lithology.default`. | 2026-11-08 |
| landslide.yaml | `meteo.weights.caine` | 0.45 | to calibrate | No source. The three sum to 1. | — |
| landslide.yaml | `meteo.weights.api` | 0.3 | to calibrate | No source. The three sum to 1. | — |
| landslide.yaml | `meteo.weights.soil` | 0.25 | to calibrate | No source. The three sum to 1. | — |
| landslide.yaml | `flood_forecast.hazard_uplift` | 0.5 | to calibrate | No source. The largest bonus a forecast flood adds to H, scaled by the ISPRA hazard. | — |
| landslide.yaml | `snow.weight` | 0.15 | to calibrate | No source. The most rain on snow adds to M. | — |
| landslide.yaml | `kinematic.weights.k` | 0.2 | to calibrate | No source cited: the file says "conservative literature values" without naming one. The share of the score when K is active. | — |
| wildfire.yaml | `weights.base` | 0.25 | to calibrate | No source. The three sum to 1 by construction, so the most flammable and steepest cell scores its normalised FWI; how they split is not measured. | — |
| wildfire.yaml | `weights.fuel` | 0.6 | to calibrate | No source. The three sum to 1 by construction, so the most flammable and steepest cell scores its normalised FWI; how they split is not measured. | — |
| wildfire.yaml | `weights.slope` | 0.15 | to calibrate | No source. The three sum to 1 by construction, so the most flammable and steepest cell scores its normalised FWI; how they split is not measured. | — |
| wildfire.yaml | `fuel.default` | 0.35 | to calibrate | No source. The value of an agricultural area (class `2`): unknown cover is not "cannot burn". | — |
| wildfire.yaml | `fuel.by_clc_prefix.1` | 0.1 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.11` | 0.05 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.2` | 0.35 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.231` | 0.64 | measured | Measured, wildfire-v1.1.0 (limen#295): observed over expected on the EFFIS perimeters 2021-23, at equal 0.25° weather node and elevation, scale k = 0.794. | not stated |
| wildfire.yaml | `fuel.by_clc_prefix.244` | 0.55 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.3` | 0.7 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.311` | 0.65 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.312` | 1 | by construction | Conifers are the reference fuel: a conifer cell on a saturated slope scores exactly its normalised FWI, so the class cutoffs read as EFFIS bands. | — |
| wildfire.yaml | `fuel.by_clc_prefix.313` | 0.8 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.321` | 0.79 | measured | Measured, wildfire-v1.1.0 (limen#295): observed over expected on the EFFIS perimeters 2021-23, at equal 0.25° weather node and elevation, scale k = 0.794. | not stated |
| wildfire.yaml | `fuel.by_clc_prefix.322` | 0.85 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.323` | 0.9 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.324` | 0.85 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.331` | 0.15 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.332` | 0.05 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.333` | 0.73 | measured | Measured, wildfire-v1.1.0 (limen#295): observed over expected on the EFFIS perimeters 2021-23, at equal 0.25° weather node and elevation, scale k = 0.794. | not stated |
| wildfire.yaml | `fuel.by_clc_prefix.334` | 0.67 | measured | Measured, wildfire-v1.1.0 (limen#295): observed over expected on the EFFIS perimeters 2021-23, at equal 0.25° weather node and elevation, scale k = 0.794. | not stated |
| wildfire.yaml | `fuel.by_clc_prefix.335` | 0 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.4` | 0.2 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |
| wildfire.yaml | `fuel.by_clc_prefix.5` | 0 | to calibrate | No source: the physical order of the file (conifers, maquis, broadleaf, grassland, farmland, urban, water), not refitted in limen#295. | — |

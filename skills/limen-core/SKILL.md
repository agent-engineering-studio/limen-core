---
name: limen-core
description: Use when code joins two or more of the open-data libraries of agent-engineering-studio (dpc-radar, icon2i, rainfall-thresholds, ispra-idrogeo, egms-client, firms-client, effis-client, fwi-chain, glofas-ewds, copernicus-ems, ingv-shakemap) or runs Limen's scoring engines - the rain against a landslide threshold, a fire inside its burnt perimeter, a forecast river peak and how far to trust it, an earthquake lowering a rain threshold, a computed index next to the official one.
---

# limen-core

The joins of Limen and its scoring engines, as pure functions. Each library
reads one source; what two sources say together lives here.

## Rules that are easy to break

- **Not measured is `None`, never 0.** An hour of rain the source did not give,
  a perimeter with no detection, a place too little observed: all `None` or
  `"not_observed"`. Do not fill them with zeros.
- **Calibration is the caller's.** Thresholds, limits, time constants and
  weights are parameters with no default (a default only switches something
  off). Do not invent them; take them from Limen's configuration or a
  measure, and say which.
- **The engines read their calibration from a folder** the application names:
  `limen_core.calibration.use(folder)` or `LIMEN_CALIBRATION_DIR`. The package
  ships no thresholds.
- **The instant of a dated landslide** is `ispra_idrogeo.dated.instant_utc`:
  its time read as Europe/Rome, or the next local midnight after its day. A
  rain hour that ends after the instant is never read.
- **Two EFFIS layers are never mixed.** Limen uses `ms:modis.ba.poly`;
  `seen_inside_all` raises on perimeters of two layers.
- **No library is imported by the joins.** They take anything shaped like the
  libraries' types (a `RainSource`, a `Hotspot`, a `PerimeterAttributes`, a
  `Credibility`, a `Trust`, a `PlaceWater`).
- **Nothing here is an alert.** The official warning is the criticality
  bulletin of the Civil Protection Department.

## Recipes

```python
from limen_core.landslide import assess  # rain before an instant vs the threshold
from limen_core.wildfire import seen_inside_all  # FIRMS power inside EFFIS perimeters
from limen_core.post_fire import frp_severity, post_fire_factor
from limen_core.flood import fluvial_evidence, hold_back, observed
from limen_core.seismic import rain_threshold_reduction
from limen_core.agreement import pair, compare, bands
from limen_core.iffi import iffi_reliability  # extra idrogeo
from limen_core.idrogeo_grounding import misattributed_numbers, unsupported_numbers
from limen_core.rain_grounding import check_rain_text
```

- IFFI: `iffi_reliability("comuni" | "regioni", istat_code)` gives an `IffiReliability` or `None`. Its field names (`frane`, `lettura`, `fonte`, ...) are Limen's JSON contract: keep them in Italian.
- Grounding: `unsupported_numbers(text, facts, question)`, `misattributed_numbers(text, facts)` (Limen's `LIMEN_RULES` before the library's), `check_rain_text(text, facts, question=...)`. They warn; they do not rewrite the text.

- Landslide: `assess(source, (lon, lat), instant, threshold, hours=..., no_rain_break_hours=..., min_event_mm=..., seismic_reduction=..., radar_gauge_factor=...)`.
- Wildfire: `seen_inside_all(perimeters, detections, window_days=5)`, then `frp_severity(seen.frp_density_mw_per_ha, params=...)`. Per cell: `latest_fire(perimeters_by_cell, detection_days_by_cell, detections_per_day, min_hotspots=..., as_of=..., window_months_max=..., severity=...)` gives `{cell: (months_since_fire, severity or None)}`.
- Flood: `hold_back(fluvial_evidence(ratio, credibility, trust, record=KNOWN_FLOODS), min_share=..., min_runs=..., blind_sizes=("small",))`.
- Evidence (extra `evidence`): `gather(plan(hazard, cells, at=..., bbox=...))`, then `render(...)` for a model. One by one: `ground_motion_before(lon, lat, day)` (EGMS series of the 1 km cell before a day, offline from the tile CSV kept with `egms init --keep tiff --keep csv`), `flood_activation_summary(code)`, `flood_water_over_place(code, geojson)` / `flood_water_around(code, lon, lat, radius_km)`. Each gives an `Evidence` with its `attribution`; a missing set-up raises `SourceNotConfiguredError`.
- Verification: `from limen_core.verification import auc, Contingency, cutoff_for_share, cutoff_at_most, event_outcome`. At an alert budget: `cutoff_for_share(values, share)` gives `(cutoff, share_fired)` (a tie may fire more than `share`); `cutoff_at_most(rows_per_hour, share)` never fires more than `share` (on a tie it rises to the next value). Zero never fires in either; `inf` means nothing fires. Do not swap them, nor use `rainfall_thresholds.measure.cutoff_at_budget` in their place: the published numbers of Limen depend on these.
- Backtest: `from limen_core.backtest import Sample, backtest, engine_scorer, landslide_events`. `backtest(samples, events, scorer, start=, end=, split_at=, horizon=, load=)` splits by time (never at random), chooses the cutoff on the train at the alert load, and reports the test overall, `by_lead` and `by_stratum`. Pass `observed=` (e.g. `ems_observed(masks, ...)`) when the events are only known where someone looked: the rest is left out, not counted as calm. The adapters take records already read; no I/O.
- Static layers (#28): `from limen_core.static_layers import from_point_hazard, from_land_cover, twi, with_layers`. `with_layers(static, from_point_hazard(found), from_land_cover(answer))` fills `slope_deg`, `lithology_class`, `imperviousness_norm`, `tree_cover_norm` and `layer_sources` (layer and edition year). A missing layer stays `None` and is listed in `StaticBreakdown.strati_ignoti`; none of them changes S beyond the slope term it already had. Before any of them replaces `iffi_density`, validate with `limen_core.susceptibility.spatial_cv` (blocks of space, never a random split).
- TWI of a DEM (extra `dem`): `from limen_core.terrain import twi, slope_deg, value_at`; `twi(dem, cell_size)` fills pits (Priority-Flood+ε), routes by D8 and returns `ln(a / tan β)` per cell, NaN where unknown (no data, the edge, flat ground without `min_slope_deg`); `value_at` reads a cell as `float | None`. A susceptibility model: `susceptibility.frequency_ratio_fit(label=..., factors=...)` as the `fit` of `spatial_cv`, `block_bootstrap(cv, versus=baseline)` for the interval of the difference. Never use `iffi_density` as a factor: the model must not learn where someone looked.
- Ground motion before a day is a measure, not a verdict: its minimums (`window_days=180`, `min_points=5`, `min_acquisitions=10`, `z=2.0`) are conservative and not calibrated; `null` numbers come with `reasons`. EMS water: `covered: false` is unknown, never "no water".

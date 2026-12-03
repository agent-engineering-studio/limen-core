# What the sources say about a cell

The readings an agent quotes next to a risk score: the radar rain of the last
day, the landslides mapped nearby, the earthquakes of the last month, the
official fire danger, the fires seen from space, the river discharge of GloFAS,
the flood activations of Copernicus EMS, the ground motion of EGMS, the sealed
soil and the tree cover around a cell (Copernicus Land, 2018). Each one
calls a library's Python function; the libraries have no servers.

```bash
pip install "limen-core[evidence]"
```

```python
from datetime import UTC, datetime

from limen_core.evidence import Cell, gather_report, plan, render

asks = plan("landslide", [Cell("c1", 16.05, 38.91)], at=datetime.now(UTC))
report = await gather_report(asks, timeout_s=20, budget_s=60)
print(render(report.evidence, report.missing))
```

A reading that fails is not dropped in silence: `report.missing` lists each
one as a `MissingReading` (`reading`, `source`, `cell`, `why`, `error`), with
`why` one of `unknown_reading`, `budget_spent`, `timeout`, `not_configured`,
`failed`, and `render` writes them as *not read*, so a radar that was down is
not taken for a day without rain. `gather` is the same call returning only the
evidence.

Some readings need set-up on the machine that runs them; without it they are
left out, as a source that is down (and, called one by one, they raise
`SourceNotConfiguredError` with a message saying what to fetch):

| Reading | Library | Needs |
| --- | --- | --- |
| `river_discharge` | glofas-ewds | a GloFAS store on disk (`$DATA_ROOT/glofas-ewds`, else `~/.cache/glofas-ewds`), filled with the `glofas-ewds` command line; Open-Meteo needs no key |
| `ground_motion` | egms-client | a CLMS service key in `EGMS_SERVICE_KEY` (its JSON) or `EGMS_SERVICE_KEY_FILE` (its path); the first read of a point downloads its L3 tile, about 60 MB, once |
| `ground_motion_before` | egms-client | the L3 CSV of the point's tile **with its time series** on disk (about 250 MB a tile) in `EGMS_CLIENT_DATA_DIR`, else `$DATA_ROOT/egms-client`, else `~/.cache/egms-client`, fetched once with `egms init --tile E46N19 --component U --keep tiff --keep csv` (that needs the CLMS key; reading does not) |
| `flood_activations`, `flood_activation_summary`, `flood_water_over_place` | copernicus-ems | nothing: Rapid Mapping is public |
| `land_cover` | imageserver-export | nothing: the EEA serves the Copernicus Land layers openly; a box of 1 km at 20 m, a few kB. The answer says the layer's `edition` (2018) |

## Readings asked one by one

Three readings answer a question an agent asks by name, not a step of a plan.
Each returns one `Evidence` (`source`, `reading`, `arguments`, `answer`,
`attribution`) and raises its failure instead of leaving it out:

```python
from limen_core.evidence import (
    flood_activation_summary,
    flood_water_around,
    flood_water_over_place,
    ground_motion_before,
)

# What the EGMS series of the 1 km cell said before a day: nothing after it is read.
motion = await ground_motion_before(16.05, 38.91, "2025-03-01")

# One Copernicus EMS activation: per product and per AOI.
summary = await flood_activation_summary("EMSR871")

# The water it observed over a place (GeoJSON), or within 3 km of a point.
water = await flood_water_around("EMSR871", 16.49, 40.47, 3.0)
```

They are in `READINGS` (`ground_motion_before` reads as of the `Ask`'s `at`,
or its `day` parameter; the EMS ones take `code`, and `place` or a cell with
`radius_km`), so a plan of one's own can name them, but not in `DEFAULT_PLAN`:
the first needs a day inside the EGMS release (December 2020 to November 2025
for `2020-2025`; today reads `too_few_acquisitions`) and a heavy table on
disk, the others an activation code that a plan of cells does not have.

**Ground motion before a day is a measure, not a verdict.** egms-client
leaves the minimums to the caller; limen-core sets conservative defaults,
not calibrated, all parameters:

| Parameter | Default | Why |
| --- | --- | --- |
| `window_days` | 180 | "before" is the last six months: 15 to 30 Sentinel-1 acquisitions |
| `min_points` | 5 | the median of at least five 100 m points of the 1 km cell, not one or two noisy ones |
| `min_acquisitions` | 10 | two thirds of the window at a 12-day revisit |
| `min_history_days` | 365 | a year of series before the window, so the season is not read as a trend (egms-client's floor) |
| `z` | 2.0 | `share_changed` counts the points whose change is beyond two standard errors |

Below a minimum the numbers are `null` and `reasons` says why
(`too_few_points`, `too_few_acquisitions`, `too_short_history`,
`not_measured`, `no_tile`). Every answer carries `note`: nobody has yet
measured that a change before a day tells cells with a landslide from the
others, and InSAR misses a slope that fails in hours.

::: limen_core.evidence

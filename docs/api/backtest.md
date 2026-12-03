# A backtest for every engine

What an engine said over a period, against the events that came after it.
The samples are split by time, never at random: the cutoff is chosen on the
train (the samples before `split_at`) to warn a fixed share of them, and the
test (from `split_at` on) pays that cutoff. The report gives the test overall,
by lead time and by stratum (IFFI reliability, radar coverage, basin size, or
any the caller names): AUC, hit rate, false alarm ratio, TSS, CSI, alerts per
hit at the alert load, and the Brier score and reliability bins when the
scores are probabilities.

The events come from the libraries, through pure adapters over records
already read: dated landslides set off by rain (`ispra-idrogeo`), observed
events and their observation masks (`copernicus-ems`), burnt perimeters
(`effis-client`) and vegetation-fire detections (`firms-client`). Reading the
records, and mapping a point or a polygon to the cells of a grid, is the
caller's.

```python
from datetime import UTC, datetime, timedelta

from limen_core.backtest import Sample, backtest, check, engine_scorer, landslide_events
from limen_core.scoring import MultiFactorScoringEngine

samples = [Sample(b.cell_id, b.dynamic.valuation_time, b, {"radar": "radar"}) for b in bundles]
events = landslide_events(dated, triggers, cell_of=cell_of)  # ispra-idrogeo records
report = backtest(
    samples,
    events,
    engine_scorer(MultiFactorScoringEngine()),
    start=datetime(2019, 1, 1, tzinfo=UTC),
    end=datetime(2025, 1, 1, tzinfo=UTC),
    split_at=datetime(2023, 1, 1, tzinfo=UTC),
    horizon=timedelta(hours=24),
    load=0.05,
)
report.test.alerts_per_hit, report.by_lead, report.by_stratum["radar"]
check(report, thresholds.calibration.backtest)  # the gates of the calibration file
```

No frozen sample is shipped yet, so no engine's numbers are written here: they
come with the first backtest run on a frozen sample.

::: limen_core.backtest

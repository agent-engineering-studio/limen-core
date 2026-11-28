"""Deterministic V1 scoring engine.

Exposes a stable interface so the V2 ML model (later prompt) can be a
drop-in replacement: :func:`score` takes a fully-assembled
:class:`CellFeatureBundle` and returns a :class:`RiskScore` — no I/O,
no LLM, no network. Assembling the bundle from DB/cache is a separate
concern (Phase 4).
"""

from typing import Any

from limen_core.scoring.engine import MultiFactorScoringEngine, score
from limen_core.scoring.regional_thresholds import (
    RegionalThresholds,
    load_regional_thresholds,
)


def __getattr__(name: str) -> Any:
    # The path depends on the calibration folder, named after this is imported.
    if name == "DEFAULT_THRESHOLDS_PATH":
        from limen_core.scoring import regional_thresholds

        return regional_thresholds.DEFAULT_THRESHOLDS_PATH
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_THRESHOLDS_PATH",
    "MultiFactorScoringEngine",
    "RegionalThresholds",
    "load_regional_thresholds",
    "score",
]

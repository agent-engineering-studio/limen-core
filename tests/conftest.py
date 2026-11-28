"""The calibration the moved tests read: Limen's own files, copied as they were at 9fbdd2d."""

from __future__ import annotations

from pathlib import Path

from limen_core import calibration

calibration.use(Path(__file__).parent / "calibration")

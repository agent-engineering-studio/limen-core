"""Where the calibration lives: a folder the application names.

The scoring engines read their thresholds, weights and class cut-offs from
YAML files. Those numbers are calibration: they belong to whoever measured
them, so this package ships none. The application says once where they are:

    from limen_core import calibration
    calibration.use("/path/to/config")

and inside that folder the engines look for ``hazards/<hazard>.yaml``
(``landslide``, ``flood``, ``wildfire``), ``hazards/cascades.yaml`` and
``soglie_frane_regionali.yaml``. Without :func:`use`, the folder named by the
environment variable ``LIMEN_CALIBRATION_DIR`` is taken.

A loader given an explicit path never looks here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

#: The environment variable read when :func:`use` was not called.
ENV: Final = "LIMEN_CALIBRATION_DIR"
#: The folder of the per-hazard files, inside the calibration folder.
HAZARDS_DIR: Final = "hazards"

_directory: Path | None = None


class CalibrationMissingError(RuntimeError):
    """No calibration folder was named: neither :func:`use` nor the environment variable."""


def use(directory: Path | str) -> None:
    """Name the folder of the calibration files, and forget what was loaded from another one."""
    global _directory
    _directory = Path(directory)
    clear()


def clear() -> None:
    """Forget the files already read, so that the next load reads them again."""
    from limen_core.cascades import config as cascades
    from limen_core.scoring import regional_thresholds

    regional_thresholds._load_cached.cache_clear()
    cascades._load_cached.cache_clear()


def directory() -> Path:
    """The calibration folder; :class:`CalibrationMissingError` when none was named."""
    if _directory is not None:
        return _directory
    named = os.environ.get(ENV)
    if named:
        return Path(named)
    raise CalibrationMissingError(
        "no calibration folder: call limen_core.calibration.use(folder), "
        f"or set {ENV}; the engines ship no thresholds of their own"
    )


def hazard_file(name: str) -> Path:
    """The file ``name`` of the per-hazard folder (``landslide.yaml``, ``cascades.yaml``)."""
    return directory() / HAZARDS_DIR / name


__all__ = [
    "ENV",
    "HAZARDS_DIR",
    "CalibrationMissingError",
    "clear",
    "directory",
    "hazard_file",
    "use",
]

"""Every weight of the calibration files has a row in ``docs/weights.md`` (#24).

A weight with no source is written as such ("to calibrate"); a weight with no
row at all is a number nobody has answered for. This test reads every
calibration YAML the tests use (and any the package ships) and fails when a
weight has no row, when a row's value is not the file's, or when a row names
a weight that is gone.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "docs" / "weights.md"
#: The calibration files: the ones the tests read, and any the package ships.
FILES = sorted(
    [
        *(ROOT / "tests" / "calibration").rglob("*.yaml"),
        *(ROOT / "src").rglob("*.yaml"),
    ]
)
STATUSES = {"measured", "by construction", "off", "to calibrate"}

#: Weights that are not under a ``weights`` block nor named ``weight``:
#: (file name, path prefix).
NAMED: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("landslide.yaml", ("static", "lithology")),
    ("landslide.yaml", ("flood_forecast", "hazard_uplift")),
    ("wildfire.yaml", ("fuel",)),
)

_ROW = re.compile(r"^\|\s*(?P<file>[^|]+?)\s*\|\s*`(?P<key>[^`]+)`\s*\|(?P<rest>.*)\|\s*$")


def _leaves(node: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], float]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, (*path, str(key)))
    elif isinstance(node, int | float) and not isinstance(node, bool):
        yield path, float(node)


def is_weight(file: str, path: tuple[str, ...]) -> bool:
    """The rule of ``docs/weights.md``: what counts as a weight."""
    if "weights" in path or path[-1] == "weight":
        return True
    return any(file == f and path[: len(p)] == p for f, p in NAMED)


def weights() -> dict[tuple[str, str], float]:
    found: dict[tuple[str, str], float] = {}
    for file in FILES:
        for path, value in _leaves(yaml.safe_load(file.read_text(encoding="utf-8"))):
            if is_weight(file.name, path):
                found[(file.name, ".".join(path))] = value
    return found


def table() -> dict[tuple[str, str], tuple[float, str, str, str]]:
    rows: dict[tuple[str, str], tuple[float, str, str, str]] = {}
    for line in TABLE.read_text(encoding="utf-8").splitlines():
        m = _ROW.match(line)
        if m is None:
            continue
        value, status, source, when = (c.strip() for c in m["rest"].split("|"))
        key = (m["file"], m["key"])
        assert key not in rows, f"docs/weights.md: {key} has two rows"
        rows[key] = (float(value), status, source, when)
    return rows


def test_the_rule_finds_weights_in_every_hazard_that_has_them() -> None:
    files = {f for f, _ in weights()}
    assert {"landslide.yaml", "wildfire.yaml"} <= files


def test_every_weight_has_a_row() -> None:
    rows = table()
    missing = [(k, v) for k, v in sorted(weights().items()) if k not in rows]
    assert not missing, (
        "These weights have no row in docs/weights.md. Add one per weight, with its value, "
        "and 'to calibrate' unless you can point to a source (a paper, a backtest run, a "
        "measurement written in the file):\n"
        + "\n".join(
            f"| {f} | `{k}` | {v:g} | to calibrate | No source. | — |" for (f, k), v in missing
        )
    )


def test_every_row_has_the_value_of_the_file() -> None:
    rows = table()
    for key, value in weights().items():
        if key in rows:
            assert rows[key][0] == pytest.approx(value), (
                f"docs/weights.md says {key} = {rows[key][0]:g}, the file says {value:g}: "
                "a changed weight needs its source (or 'to calibrate') updated too"
            )


def test_no_row_names_a_weight_that_is_gone() -> None:
    gone = sorted(set(table()) - set(weights()))
    assert not gone, f"docs/weights.md has rows for weights no file has: {gone}"


def test_every_row_says_where_it_comes_from() -> None:
    for key, (_, status, source, when) in table().items():
        assert status in STATUSES, f"{key}: status {status!r} is not one of {sorted(STATUSES)}"
        assert source, f"{key}: no source text"
        if status == "measured":
            assert when and when != "—", f"{key}: a measurement needs its date (or 'not stated')"


def test_the_stale_w_h_comment_is_gone() -> None:
    text = (ROOT / "tests" / "calibration" / "hazards" / "landslide.yaml").read_text("utf-8")
    assert "always 0 in V1" not in text

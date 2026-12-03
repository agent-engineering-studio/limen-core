"""The small numeric helpers the scoring modules share, written once (#29).

Private: the modules import them under their old private names. Each is the
exact expression the modules carried, so the results are the same to the bit.
``limen_common`` 0.1 has no sigmoid or clamp; if it gains them, this module is
where the switch happens.
"""

from __future__ import annotations

import math


def sigmoid(z: float) -> float:
    """The logistic function, written so that ``exp`` never overflows."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def clamp01(x: float) -> float:
    """``x`` held in [0, 1]; ``NaN`` becomes 0 so it never reaches a score."""
    if x != x:  # NaN
        return 0.0
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def bell(x: float, *, peak: float, denominator: float) -> float:
    """The Gaussian bell ``exp(-(x - peak)^2 / denominator)``, 1 at the peak."""
    return math.exp(-((x - peak) ** 2) / denominator)

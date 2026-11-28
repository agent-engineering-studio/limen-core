"""Two measures of the same thing, side by side: how far apart they are.

Made for the fire weather index: the one computed with ``fwi-chain`` next to
the official ones (the EFFIS rasters read by ``effis-client``, the Copernicus
reanalysis read by ``glofas-ewds``). Each library gives its own numbers; the
pairing of the two, and what the difference means, is a join and lives here.
It works for any two series of numbers.

:func:`pair` joins two sets by key (a place and a day, say); :func:`compare`
gives, for each component, the mean difference, the absolute and the squared
error, the correlation and, when a ``classify`` is given, how often the two
fall in the same class and how often ours is above.

It measures agreement, not truth: an official value is a reference, and two
models that agree can both be wrong. Pure functions, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True, slots=True)
class Agreement:
    """How one component of ours stands against the reference."""

    component: str
    #: How many pairs.
    n: int
    #: The mean of ours minus the reference: positive means ours is higher.
    bias: float
    #: The mean absolute difference.
    mae: float
    #: The root of the mean squared difference.
    rmse: float
    #: Pearson's correlation; ``None`` with fewer than three pairs or no variance.
    r: float | None
    #: The share of pairs in the same class; ``None`` when the component is not classified.
    same_class: float | None = None
    #: The share of pairs with ours at least one class above: the direction that alarms.
    above: float | None = None


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson's correlation; ``None`` with fewer than three pairs or no variance."""
    n = len(xs)
    if n < 3:
        return None
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def bands(lower_bounds: Sequence[float]) -> Callable[[float], int]:
    """A ``classify`` for :func:`compare`: the rank of the band a value falls in.

    ``lower_bounds`` are the lower edges of the bands above the lowest, in
    growing order: a value below the first is in band 0, one at or above the
    last is in the highest.
    """
    edges = tuple(lower_bounds)
    if any(b <= a for a, b in pairwise(edges)):
        raise ValueError(f"lower_bounds must grow, got {edges}")

    def classify(value: float) -> int:
        return sum(1 for edge in edges if value >= edge)

    return classify


def pair[K: Hashable](
    ours: Mapping[K, Mapping[str, float | None]],
    reference: Mapping[K, Mapping[str, float | None]],
) -> dict[str, list[tuple[float, float]]]:
    """The pairs ``(ours, reference)`` of each component, on the keys both have.

    A key is whatever tells two values to be the same thing: a place and a
    day. A component missing or ``None`` on either side gives no pair: not
    measured is not zero. The pairs follow the order of ``ours``.
    """
    out: dict[str, list[tuple[float, float]]] = {}
    for key, values in ours.items():
        other = reference.get(key)
        if other is None:
            continue
        for component, value in values.items():
            against = other.get(component)
            if value is None or against is None:
                continue
            out.setdefault(component, []).append((value, against))
    return out


def compare(
    pairs: Mapping[str, Sequence[tuple[float, float]]],
    *,
    classify: Callable[[float], int] | None = None,
    classified: Collection[str] = ("fwi",),
) -> list[Agreement]:
    """The agreement of each component, in the order of ``pairs``; one with no pairs is left out.

    ``classify`` turns a value into the rank of its class (0 the lowest): with
    it, the components named in ``classified`` also get ``same_class`` and
    ``above``. The classes are the caller's: the danger classes of a service,
    or the bands of a score.
    """
    out: list[Agreement] = []
    for component, values in pairs.items():
        if not values:
            continue
        mine = [a for a, _ in values]
        theirs = [b for _, b in values]
        diff = [a - b for a, b in values]
        n = len(values)
        same = above = None
        if classify is not None and component in classified:
            classes = [(classify(a), classify(b)) for a, b in values]
            same = sum(1 for a, b in classes if a == b) / n
            above = sum(1 for a, b in classes if a > b) / n
        out.append(
            Agreement(
                component=component,
                n=n,
                bias=sum(diff) / n,
                mae=sum(abs(d) for d in diff) / n,
                rmse=math.sqrt(sum(d * d for d in diff) / n),
                r=pearson(mine, theirs),
                same_class=same,
                above=above,
            )
        )
    return out


__all__ = ["Agreement", "bands", "compare", "pair", "pearson"]

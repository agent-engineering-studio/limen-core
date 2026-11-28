"""The joins of Limen: what the open-data libraries mean together.

Each library reads one source and stops there. What two of them say together
(a burn seen by satellite inside a mapped perimeter, an earthquake and the
rain that follows it, a computed index next to the official one) is a join,
and it lives here. Pure functions over plain values: no I/O, no database, no
network.

* :mod:`limen_core.seismic`: how long a slope stays shaken, and how much the
  rain threshold is lowered after an earthquake;
* :mod:`limen_core.post_fire`: for how long, and how much, a burnt slope is
  more ready to fail;
* :mod:`limen_core.agreement`: two measures of the same thing, side by side;
* :mod:`limen_core.verification`: how good a warning was (separation,
  contingency, calibration, lead time, the outcome of a warned event).
"""

from importlib.metadata import version

__version__ = version("limen-core")

__all__ = ["__version__"]

"""The rain numbers of a text, checked against the rain facts it was written from.

A model that tells a rainfall event in words can invent a number, write the
threshold in mm as if it were mm/h, or round a figure the wrong way.
``rainfall_thresholds.check.check_text`` finds the three; :func:`check_rain_text`
is that check, reached through limen-core so that an agent depends on one
package for the grounding of rain and of IdroGEO
(:mod:`limen_core.idrogeo_grounding`).

The facts are mappings whose keys name their unit (``cumulated_mm``,
``duration_h``, ``intensity_mm_h``, ``threshold_intensity_mm_h``): the unit
of a fact is read from the end of its key. Dates and clock times in the text
are not checked, nor the numbers that are in the question.

No extra needed: rainfall-thresholds is a dependency of limen-core.
"""

from __future__ import annotations

from typing import Any

from rainfall_thresholds.check import Misquote, check_text


def check_rain_text(text: str, facts: Any, *, question: str = "") -> list[Misquote]:
    """The numbers of ``text`` that are not facts of their unit. Empty: faithful.

    Each :class:`Misquote` (the one of ``limen_common.check``, since
    rainfall-thresholds 0.7) says the number as written (``said``), its
    ``unit``, the ``fault`` (``invented``, ``unit``, ``rounded``) and the fact
    it is closest to (``key``, ``fact``). A number such
    as ``10.10.26`` may raise :class:`ValueError`: a caller that only warns
    should catch it.
    """
    return check_text(text, facts, question=question)


__all__ = ["Misquote", "check_rain_text"]

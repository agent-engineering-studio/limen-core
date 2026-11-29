"""The source and the numbers of IdroGEO data in the texts Limen writes.

Every answer read from ispra-idrogeo carries ``source`` (the right citation
and licence: IFFI and events CC BY-SA 4.0, indicators CC BY 4.0), and
``ispra_idrogeo.grounding.check_text`` lists the numbers of a text that the
data do not support. Here, thin functions over those, for the texts written
with IdroGEO data in them:

* :func:`source_of`: the ``source`` of an answer;
* :func:`unsupported_numbers`: the numbers that no fact supports;
* :func:`misattributed_numbers`: the numbers said of a figure that is not theirs.

``check_text`` says that a number **exists** in the facts, not that it is
said of the right thing: "Bari has 53 landslides" passes if 53 is any number
of the facts. Pass only the facts the text was written from. ``check_claims``
reads what a number is said of and compares it with that figure: its rules
speak the names of the ISPRA API, and :data:`LIMEN_RULES` adds rules for the
names of :class:`limen_core.iffi.IffiReliability`, which is what Limen's
briefing receives. Counts only: shares are fractions in the facts and
percentages in the text.

Needs the ``idrogeo`` extra (``pip install "limen-core[idrogeo]"``):
``ispra_idrogeo`` is imported with this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ispra_idrogeo.grounding import RULES, Misquote, Rule, check_claims, check_text

_LANDSLIDE = ("frana", "frane", "franos", "landslide")
_DAY = ("giorno", "day")
#: Before the library's: with the same words the first one wins, and the
#: library's ``frane_totali`` is not in Limen's facts, so it would check nothing.
LIMEN_RULES: tuple[Rule, ...] = (
    Rule("frane_al_giorno", (_LANDSLIDE, _DAY), share=False),
    Rule(
        "frane",
        (_LANDSLIDE,),
        share=False,
        # The exclusion holds for the whole sentence: "giorno" or "dal 2021"
        # here would take the total away from the very sentence of the IFFI reading.
        without=("resident", "persone", "abitanti", "popolazione", "edific", "km", "event"),
    ),
)


def source_of(response: Mapping[str, Any]) -> str | None:
    """The ``source`` (or ``idrogeo_source``) of an IdroGEO answer, stripped, if there is one."""
    for key in ("source", "idrogeo_source"):
        value = response.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def unsupported_numbers(text: str, facts: Any, question: str = "") -> list[str]:
    """The numbers and dates of ``text`` that no number of ``facts`` supports.

    ``question`` is the text the answer started from (the request, the message
    to the model): its numbers count as supported too. Empty: all found.
    """
    return check_text(text, facts, question)


def misattributed_numbers(text: str, facts: Any) -> list[Misquote]:
    """The numbers of ``text`` said of a figure of ``facts`` that is not theirs.

    "Puglia has 4,038 landslides" when 4,038 in the facts are the landslides
    dated to the day: :func:`unsupported_numbers` lets it pass, this does not.
    Empty: nothing misattributed; a number it cannot place is left to the other.
    """
    return check_claims(text, facts, (*LIMEN_RULES, *RULES))


__all__ = [
    "LIMEN_RULES",
    "Misquote",
    "misattributed_numbers",
    "source_of",
    "unsupported_numbers",
]

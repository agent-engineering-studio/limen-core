# The numbers of a text

A model that writes from facts can invent a number, put it in the wrong
unit, or say a true number of the wrong thing. These functions list such
numbers; they do not change the text: a person decides.

```python
from limen_core.idrogeo_grounding import misattributed_numbers, unsupported_numbers
from limen_core.rain_grounding import check_rain_text

facts = {"frane": 12000, "frane_al_giorno": 4038}
misattributed_numbers("In Puglia IFFI censisce 4.038 frane.", facts)
# [Misquote(said='4.038', key='frane', fact=12000.0)]
```

`idrogeo_grounding` needs the `idrogeo` extra; `rain_grounding` needs none.

::: limen_core.idrogeo_grounding

::: limen_core.rain_grounding

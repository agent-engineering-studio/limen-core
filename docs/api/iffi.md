# How far to trust IFFI

How much the IFFI landslide inventory can be trusted in a municipality or a
region: how many of its landslides are dated, how many to the day, how many
are mapped for the hazard of the area against Italy, and the sentence that
says it, in Italian and English. To show next to the IFFI contribution of a
score: it changes no score.

```bash
pip install "limen-core[idrogeo]"
```

```python
from limen_core.iffi import iffi_reliability

bari = iffi_reliability("comuni", "072006")
print(bari.lettura)
```

The field names of `IffiReliability` stay in Italian: they are the JSON
contract of Limen's API, its frontend, its prompts and its grounding rules.

::: limen_core.iffi

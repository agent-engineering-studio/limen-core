# What the sources say about a cell

The readings an agent quotes next to a risk score: the radar rain of the last
day, the landslides mapped nearby, the earthquakes of the last month, the
official fire danger, the fires seen from space. Each one calls a library's
Python function; the libraries have no servers.

```bash
pip install "limen-core[evidence]"
```

```python
from datetime import UTC, datetime

from limen_core.evidence import Cell, gather, plan, render

asks = plan("landslide", [Cell("c1", 16.05, 38.91)], at=datetime.now(UTC))
evidence = await gather(asks, timeout_s=20, budget_s=60)
print(render(evidence))
```

::: limen_core.evidence

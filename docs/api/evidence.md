# What the sources say about a cell

The readings an agent quotes next to a risk score: the radar rain of the last
day, the landslides mapped nearby, the earthquakes of the last month, the
official fire danger, the fires seen from space, the river discharge of GloFAS,
the flood activations of Copernicus EMS, the ground motion of EGMS. Each one
calls a library's Python function; the libraries have no servers.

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

Three readings need set-up on the machine that runs them; without it they are
left out, as a source that is down:

| Reading | Library | Needs |
| --- | --- | --- |
| `river_discharge` | glofas-ewds | a GloFAS store on disk (`$DATA_ROOT/glofas-ewds`, else `~/.cache/glofas-ewds`), filled with the `glofas-ewds` command line; Open-Meteo needs no key |
| `ground_motion` | egms-client | a CLMS service key in `EGMS_SERVICE_KEY` (its JSON) or `EGMS_SERVICE_KEY_FILE` (its path); the first read of a point downloads its L3 tile, about 60 MB, once |
| `flood_activations` | copernicus-ems | nothing: the Rapid Mapping list is public |

::: limen_core.evidence

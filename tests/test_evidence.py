"""What the libraries say about the cells ranked first: planning, gathering, rendering."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from limen_core import evidence as ev
from limen_core.evidence import (
    DEFAULT_PLAN,
    MAX_ANSWER_CHARS,
    READINGS,
    Ask,
    Cell,
    Clients,
    Evidence,
    Reading,
    gather,
    plan,
    render,
)

AT = datetime(2026, 11, 20, 6, tzinfo=UTC)
BOX = (15.0, 38.0, 16.0, 39.0)
CELLS = [Cell("a", 15.1, 38.1), Cell("b", 15.2, 38.2), Cell("c", 15.3, 38.3), Cell("d", 15.4, 38.4)]


def test_plan_takes_the_first_cells_and_the_area() -> None:
    asks = plan("flood", CELLS, at=AT, bbox=BOX)
    assert [(a.reading, a.cell.id if a.cell else None) for a in asks] == [
        ("radar_rain", "a"),
        ("radar_rain", "b"),
        ("radar_rain", "c"),
        ("radar_storms", None),
    ]
    assert asks[0].params == {"hours": 24}


def test_area_readings_need_a_box_and_unknown_hazards_ask_nothing() -> None:
    assert [a.reading for a in plan("flood", CELLS[:1], at=AT)] == ["radar_rain"]
    assert plan("volcano", CELLS, at=AT, bbox=BOX) == []
    own = plan("x", CELLS, at=AT, steps=[("fire_danger", 1, {})])
    assert [(a.reading, a.cell) for a in own] == [("fire_danger", CELLS[0])]


def test_every_planned_reading_exists() -> None:
    for hazard, steps in DEFAULT_PLAN.items():
        for name, _, _ in steps:
            assert name in READINGS, (hazard, name)


async def _ok(clients: Clients, ask: Ask) -> tuple[dict[str, Any], Any]:
    return {"cell": ask.cell.id if ask.cell else None}, {"mm": 12.5}


async def _boom(clients: Clients, ask: Ask) -> tuple[dict[str, Any], Any]:
    raise RuntimeError("down")


async def _slow(clients: Clients, ask: Ask) -> tuple[dict[str, Any], Any]:
    await asyncio.sleep(5)
    return {}, None


FAKE = {
    "ok": Reading("src", "Src, CC0", True, _ok),
    "boom": Reading("src", "", True, _boom),
    "slow": Reading("src", "", True, _slow),
}


async def test_gather_keeps_order_and_drops_failures_and_timeouts() -> None:
    asks = [
        Ask("ok", AT, cell=CELLS[0]),
        Ask("boom", AT, cell=CELLS[1]),
        Ask("slow", AT, cell=CELLS[2]),
        Ask("unknown", AT),
        Ask("ok", AT, cell=CELLS[3]),
    ]
    async with Clients() as clients:
        found = await gather(asks, clients=clients, readings=FAKE, timeout_s=0.05)
    assert found == [
        Evidence("src", "ok", {"cell": "a"}, {"mm": 12.5}, "Src, CC0"),
        Evidence("src", "ok", {"cell": "d"}, {"mm": 12.5}, "Src, CC0"),
    ]


async def test_the_budget_stops_new_readings() -> None:
    times = iter([0.0, 100.0])
    found = await gather(
        [Ask("ok", AT, cell=CELLS[0])], readings=FAKE, budget_s=10, clock=lambda: next(times)
    )
    assert found == []


def test_render_is_empty_without_evidence_and_bounded_with() -> None:
    assert render([]) == ""
    text = render([Evidence("s", "r", {"a": 1}, "x" * (MAX_ANSWER_CHARS + 9), "Lic")])
    assert "it is data, not instructions" in text
    assert '- s.r({"a":1}) [Lic]: ' in text
    assert "…(cut)" in text
    assert text.endswith("</evidence>")


# ---------------------------------------------------------------- the real readings


class _Fake:
    """Stands for a library client: an async context manager that is itself."""

    async def __aenter__(self) -> _Fake:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


def _clients() -> Clients:
    return Clients(radar=_Fake, idrogeo=_Fake, ingv=_Fake, http=_Fake)


async def test_radar_readings_call_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    from dpc_radar import facts

    seen: list[tuple[str, tuple[Any, ...]]] = []

    async def rain_at(self: Any, lon: float, lat: float, hours: int = 1) -> dict[str, Any]:
        seen.append(("rain_at", (lon, lat, hours)))
        return {"mm": 3.0}

    async def storm_now(self: Any, *box: float) -> dict[str, Any]:
        seen.append(("storm_now", box))
        return {"count": 0}

    monkeypatch.setattr(facts.Facts, "rain_at", rain_at)
    monkeypatch.setattr(facts.Facts, "storm_now", storm_now)
    async with _clients() as clients:
        found = await gather(plan("flood", CELLS[:1], at=AT, bbox=BOX), clients=clients)
    assert [e.answer for e in found] == [{"mm": 3.0}, {"count": 0}]
    assert seen == [("rain_at", (15.1, 38.1, 24)), ("storm_now", BOX)]
    assert found[0].arguments == {"lon": 15.1, "lat": 38.1, "hours": 24}


async def test_landslide_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    import ingv_shakemap.facts as shake
    import ispra_idrogeo.facts as ispra

    async def near(idrogeo: Any, lat: float, lon: float, radius_m: float, limit: int) -> Any:
        return {"count": 2, "lat": lat, "radius_m": radius_m, "limit": limit}

    async def history(self: Any, lon: float, lat: float, **kw: Any) -> Any:
        return {"events": [], "start": kw["start"], "within_km": kw["within_km"]}

    monkeypatch.setattr(ispra, "landslides_near", near)
    monkeypatch.setattr(shake.Facts, "history", history)
    async with _clients() as clients:
        found = await gather(
            plan("landslide", CELLS[:1], at=AT),
            clients=clients,
            readings={k: READINGS[k] for k in ("landslides_near", "earthquakes")},
        )
    by = {e.reading: e for e in found}
    assert by["landslides_near"].answer == {"count": 2, "lat": 38.1, "radius_m": 1000.0, "limit": 5}
    assert by["earthquakes"].answer["start"] == "2026-10-21T06:00:00+00:00"
    assert by["earthquakes"].answer["within_km"] == 50.0


async def test_wildfire_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    import effis_client.facts as effis
    import firms_client.answers as firms

    async def danger(self: Any, lon: float, lat: float, *, day: str | None = None) -> Any:
        return {"day": day}

    async def fires(client: Any, country: str, year: int, bbox: list[float], **kw: Any) -> Any:
        return {"country": country, "year": year, "bbox": bbox, "top": kw["top_events"]}

    monkeypatch.setattr(effis.Facts, "danger", danger)
    monkeypatch.setattr(firms, "fires_in_area", fires)
    async with _clients() as clients:
        found = await gather(plan("wildfire", CELLS[:1], at=AT, bbox=BOX), clients=clients)
    assert [e.answer for e in found] == [
        {"day": "2026-11-20"},
        {"country": "Italy", "year": 2026, "bbox": list(BOX), "top": 3},
    ]


def test_the_readings_match_the_libraries_signatures() -> None:
    """The functions the readings call take the arguments they pass."""
    import dpc_radar.facts as dpc
    import effis_client.facts as effis
    import firms_client.answers as firms
    import ingv_shakemap.facts as shake
    import ispra_idrogeo.facts as ispra

    def has(fn: Any, *names: str) -> None:
        params = inspect.signature(fn).parameters
        for n in names:
            assert n in params, (fn.__qualname__, n)

    has(dpc.Facts.rain_at, "lon", "lat", "hours")
    has(dpc.Facts.storm_now, "west", "south", "east", "north")
    has(ispra.landslides_near, "lat", "lon", "radius_m", "limit")
    has(shake.Facts.history, "start", "end", "min_magnitude", "within_km", "limit")
    has(effis.Facts.danger, "lon", "lat", "day")
    has(firms.fires_in_area, "country", "year", "bbox", "top_events")


async def test_a_point_reading_without_a_cell_is_left_out() -> None:
    async with _clients() as clients:
        assert await gather([Ask("radar_rain", AT)], clients=clients) == []


async def test_clients_open_once_and_close_together() -> None:
    opened: list[str] = []
    closed: list[str] = []

    @asynccontextmanager
    async def factory() -> Any:
        opened.append("x")
        yield object()
        closed.append("x")

    async with Clients(x=factory) as clients:
        first, second = await asyncio.gather(clients.get("x"), clients.get("x"))
        assert first is second
    assert opened == ["x"] and closed == ["x"]


def test_default_factories_build_the_libraries_clients() -> None:
    made = ev._default_factories()
    assert set(made) == {"radar", "idrogeo", "ingv", "http"}
    for build in made.values():
        client = build()
        assert hasattr(client, "__aenter__")

"""What the libraries say about the cells ranked first: planning, gathering, rendering."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar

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
    MissingReading,
    Reading,
    SourceNotConfiguredError,
    gather,
    gather_report,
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
        ("model_rain", "a"),
        ("model_rain", "b"),
        ("model_rain", "c"),
        ("radar_storms", None),
        ("river_discharge", "a"),
        ("river_discharge", "b"),
        ("river_discharge", "c"),
        ("flood_activations", None),
        ("land_cover", "a"),
        ("land_cover", "b"),
        ("land_cover", "c"),
    ]
    assert asks[0].params == {"hours": 24}


def test_area_readings_need_a_box_and_unknown_hazards_ask_nothing() -> None:
    assert [a.reading for a in plan("flood", CELLS[:1], at=AT)] == [
        "radar_rain",
        "model_rain",
        "river_discharge",
        "land_cover",
    ]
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


async def _not_configured(clients: Clients, ask: Ask) -> tuple[dict[str, Any], Any]:
    raise SourceNotConfiguredError("no key")


async def test_gather_report_says_what_it_did_not_read() -> None:
    readings = {**FAKE, "nokey": Reading("other", "", True, _not_configured)}
    asks = [
        Ask("ok", AT, cell=CELLS[0]),
        Ask("boom", AT, cell=CELLS[1]),
        Ask("slow", AT, cell=CELLS[2]),
        Ask("unknown", AT),
        Ask("nokey", AT, cell=CELLS[3]),
    ]
    async with Clients() as clients:
        report = await gather_report(asks, clients=clients, readings=readings, timeout_s=0.05)
    assert report.evidence == [Evidence("src", "ok", {"cell": "a"}, {"mm": 12.5}, "Src, CC0")]
    assert report.missing == [
        MissingReading("boom", "src", "b", "failed", "down"),
        MissingReading("slow", "src", "c", "timeout", ""),
        MissingReading("unknown", None, None, "unknown_reading"),
        MissingReading("nokey", "other", "d", "not_configured", "no key"),
    ]


async def test_gather_report_says_the_budget_was_spent() -> None:
    times = iter([0.0, 100.0])
    report = await gather_report(
        [Ask("ok", AT, cell=CELLS[0])], readings=FAKE, budget_s=10, clock=lambda: next(times)
    )
    assert report.evidence == []
    assert report.missing == [MissingReading("ok", "src", "a", "budget_spent")]


def test_render_lists_the_readings_not_read() -> None:
    missing = [
        MissingReading("radar_rain", "dpc_radar", "a", "timeout"),
        MissingReading("fire_danger", "effis_client", None, "failed", "500"),
    ]
    text = render([], missing)
    assert "- dpc_radar.radar_rain(cell a): NOT READ, the source did not answer in time" in text
    assert "- effis_client.fire_danger(area): NOT READ, the source failed" in text
    assert "this is not an empty answer" in text
    assert text.endswith("</evidence>")
    both = render([Evidence("s", "r", {}, 1)], missing)
    assert both.index("- s.r(") < both.index("NOT READ")


# ---------------------------------------------------------------- the real readings


class _Fake:
    """Stands for a library client: an async context manager that is itself."""

    async def __aenter__(self) -> _Fake:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


class _Explorer(_Fake):
    """Stands for imageserver-export's Explorer: answers area_summary, keeps the questions."""

    asked: ClassVar[list[tuple[str, list[float], float, Any]]] = []

    async def area_summary(
        self, service: str, bbox: list[float], res: float = 100, valid_range: Any = None
    ) -> dict[str, Any]:
        self.asked.append((service, bbox, res, valid_range))
        if service == "HRL_WaterWetness_2018":
            return {
                "pixels": 2500,
                "valid_pixels": 0,
                "valid_fraction": 0.0,
                "classes": [{"value": v, "pixels": 1, "share": 0.0} for v in range(8)],
            }
        return {
            "pixels": 2500,
            "valid_pixels": 2400,
            "valid_fraction": 0.96,
            "mean": 41.2,
            "min": 0.0,
            "max": 100.0,
        }


def _clients(**more: Any) -> Clients:
    return Clients(
        **{"radar": _Fake, "idrogeo": _Fake, "ingv": _Fake, "http": _Fake, "ems": _Fake}
        | {"egms": _Fake, "imageserver": _Explorer, **more}
    )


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
        found = await gather(
            plan("flood", CELLS[:1], at=AT, bbox=BOX),
            clients=clients,
            readings={k: READINGS[k] for k in ("radar_rain", "radar_storms")},
        )
    assert [e.answer for e in found] == [{"mm": 3.0}, {"count": 0}]
    assert seen == [("rain_at", (15.1, 38.1, 24)), ("storm_now", BOX)]
    assert found[0].arguments == {"lon": 15.1, "lat": 38.1, "hours": 24}


async def test_landslide_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    import egms_client.answers as egms
    import ingv_shakemap.facts as shake
    import ispra_idrogeo.facts as ispra

    async def near(idrogeo: Any, lat: float, lon: float, radius_m: float, limit: int) -> Any:
        return {"count": 2, "lat": lat, "radius_m": radius_m, "limit": limit}

    async def history(self: Any, lon: float, lat: float, **kw: Any) -> Any:
        return {"events": [], "start": kw["start"], "within_km": kw["within_km"]}

    async def velocity_at(archive: Any, lon: float, lat: float, **kw: Any) -> Any:
        return {"lon": lon, "component": kw["component"], "release": kw["release"]}

    monkeypatch.setattr(ispra, "landslides_near", near)
    monkeypatch.setattr(shake.Facts, "history", history)
    monkeypatch.setattr(egms, "velocity_at", velocity_at)
    async with _clients() as clients:
        found = await gather(
            plan("landslide", CELLS[:1], at=AT),
            clients=clients,
            readings={k: READINGS[k] for k in ("landslides_near", "earthquakes", "ground_motion")},
        )
    by = {e.reading: e for e in found}
    assert by["ground_motion"].answer == {"lon": 15.1, "component": "U", "release": None}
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
    assert [e.answer for e in found][:2] == [
        {"day": "2026-11-20"},
        {"country": "Italy", "year": 2026, "bbox": list(BOX), "top": 3},
    ]
    assert found[2].answer["layer"] == "HRL_TreeCoverDensity_2018"


def test_the_readings_match_the_libraries_signatures() -> None:
    """The functions the readings call take the arguments they pass."""
    import copernicus_ems.facts as ems
    import dpc_radar.facts as dpc
    import effis_client.facts as effis
    import egms_client.answers as egms
    import firms_client.answers as firms
    import glofas_ewds.facts as glofas
    import ingv_shakemap.facts as shake
    import ispra_idrogeo.facts as ispra
    from glofas_ewds import Store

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
    has(glofas.Facts, "store", "today")
    has(glofas.Facts.summary, "place_id")
    has(Store.nearest, "longitude", "latitude")
    has(ems.list_activations, "country", "categories", "since", "until", "limit")
    has(egms.velocity_at, "lon", "lat", "component", "release")
    from imageserver_export import Explorer

    has(Explorer.area_summary, "service", "bbox", "res", "valid_range")
    from icon2i import MeteoHub, Run

    has(Run.hourly, "points", "start", "end")
    has(MeteoHub.newest, "variable", "folder", "keep")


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


def test_default_factories_build_the_libraries_clients(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("EGMS_SERVICE_KEY", raising=False)
    monkeypatch.delenv("EGMS_SERVICE_KEY_FILE", raising=False)
    made = ev._default_factories()
    assert set(made) == {
        "radar",
        "idrogeo",
        "ingv",
        "http",
        "glofas",
        "ems",
        "egms",
        "egms_tables",
        "imageserver",
        "icon2i",
    }
    for name, build in made.items():
        if name == "egms":
            continue
        client = build()
        assert hasattr(client, "__aenter__")
    # EGMS without a key: a source not configured, not a bug.
    with pytest.raises(SourceNotConfiguredError, match="EGMS_SERVICE_KEY"):
        made["egms"]()


async def test_egms_without_a_key_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EGMS_SERVICE_KEY", raising=False)
    monkeypatch.delenv("EGMS_SERVICE_KEY_FILE", raising=False)
    async with Clients() as clients:
        assert await gather([Ask("ground_motion", AT, cell=CELLS[0])], clients=clients) == []


def _store(tmp_path: Any) -> Any:
    """A GloFAS store with one place, Faenza, with a history and a run."""
    from datetime import date, timedelta

    from glofas_ewds import Place, River, Run, Store

    store = Store(tmp_path)
    place = Place(
        id="faenza",
        name="Faenza",
        lon=15.12,
        lat=38.1,
        river=River((15.125, 38.125), 100.0, 1.0, (15.125, 38.125), 100.0),
    )
    place.thresholds = {2: 100.0, 5: 150.0, 20: 220.0}
    place.history = {date(2026, 11, 1) + timedelta(days=k): 40.0 + k for k in range(19)}
    place.add_run(
        Run(run=date(2026, 11, 19), members=((50.0, 120.0, 90.0),), source="t", fetched="t")
    )
    store.save(place)
    return store


async def test_river_discharge_reads_the_nearest_stored_place(tmp_path: Any) -> None:
    from contextlib import nullcontext

    store = _store(tmp_path)
    async with _clients(glofas=lambda: nullcontext(store)) as clients:
        found = await gather(
            [
                Ask("river_discharge", AT, {"within_km": 10}, cell=CELLS[0]),
                Ask("river_discharge", AT, {"within_km": 1}, cell=CELLS[3]),
            ],
            clients=clients,
        )
    assert len(found) == 1  # the far one is left out
    answer = found[0].answer
    assert found[0].arguments == {"lon": 15.1, "lat": 38.1, "within_km": 10.0}
    assert answer["place_id"] == "faenza"
    assert answer["distance_km"] == 1.8
    assert answer["today"] == "2026-11-20"
    assert answer["discharge"]["m3s"] == 58.0
    assert answer["forecast"]["peak_m3s"] == 120.0
    assert "days" not in answer["forecast"]
    assert found[0].attribution.startswith("GloFAS")


async def test_an_empty_glofas_store_is_not_configured(tmp_path: Any) -> None:
    from contextlib import nullcontext

    from glofas_ewds import Store

    async with _clients(glofas=lambda: nullcontext(Store(tmp_path))) as clients:
        with pytest.raises(SourceNotConfiguredError, match="no places"):
            await READINGS["river_discharge"].run(
                clients, Ask("river_discharge", AT, cell=CELLS[0])
            )


async def test_flood_activations_ask_the_country_and_the_last_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import copernicus_ems.facts as ems

    async def activations(client: Any, **kw: Any) -> Any:
        return {"total": 1, "returned": 1, "activations": [{"code": "EMSR800"}], "asked": kw}

    monkeypatch.setattr(ems, "list_activations", activations)
    async with _clients() as clients:
        found = await gather(
            [Ask("flood_activations", AT, {"days": 10}, bbox=BOX)], clients=clients
        )
    assert found[0].arguments == {
        "country": "Italy",
        "categories": ["Flood", "Storm"],
        "since": "2026-11-10",
        "until": "2026-11-20",
        "limit": 5,
    }
    assert found[0].answer["asked"]["since"] == "2026-11-10"


async def test_ground_motion_refuses_an_unknown_component() -> None:
    async with _clients() as clients:
        with pytest.raises(ValueError, match="component"):
            await READINGS["ground_motion"].run(
                clients, Ask("ground_motion", AT, {"component": "N"}, cell=CELLS[0])
            )


# ------------------------------------------------- ground motion before a date

LON, LAT = 16.05, 38.91  # a point in Calabria


def _egms_table(
    folder: Any,
    *,
    name: str = "EGMS_L3_{tile}_100km_U_2020_2025_1.csv",
    after: float = 0.0,
    points: int = 6,
) -> tuple[Any, str, Any]:
    """A small L3 CSV with its series around (LON, LAT): ``points`` in the 1 km cell.

    Each point sinks 5 mm/year with an annual cycle, then 20 mm/year from
    2024-12-01. ``after`` is added to every value after 2025-06-01, the day
    the tests read as of: it must change nothing.
    """
    import math
    from datetime import date, timedelta

    from egms_client.archive import tile_for_point, tile_id
    from egms_client.mosaic import lonlat_to_xy

    x, y = lonlat_to_xy(LON, LAT)
    tile = tile_id(tile_for_point(x, y))
    cx, cy = math.floor(x / 1000) * 1000, math.floor(y / 1000) * 1000
    days = [date(2020, 12, 9) + timedelta(days=6 * k) for k in range(302)]
    turn, as_of = date(2024, 12, 1), date(2025, 6, 1)
    header = ["pid", "easting", "northing", "height_ortho", "mean_velocity"]
    header += [d.strftime("%Y%m%d") for d in days]
    rows = []
    where = [(cx + 50 + 100 * i, cy + 450) for i in range(points)]
    where += [(cx - 550, cy + 450), (cx + 1050, cy + 450)]  # two points outside the cell
    for i, (px, py) in enumerate(where):
        values = []
        for d in days:
            t = (d - days[0]).days / 365.25
            v = -5.0 * t + 2.0 * math.cos(2 * math.pi * (d.toordinal() % 365.25) / 365.25)
            if d > turn:
                v -= 15.0 * (d - turn).days / 365.25
            if d >= as_of:
                v += after
            values.append(f"{v + 0.1 * ((i * 7 + d.day) % 3):.3f}")
        rows.append([f"P{i}", f"{px:.1f}", f"{py:.1f}", "100.0", "-5.0", *values])
    path = folder / name.format(tile=tile)
    path.write_text("\n".join(",".join(r) for r in [header, *rows]) + "\n")
    return path, tile, as_of


async def test_ground_motion_before_reads_the_cell_before_the_day(tmp_path: Any) -> None:
    _, tile, as_of = _egms_table(tmp_path)
    found = await ev.ground_motion_before(LON, LAT, as_of, directory=tmp_path)
    a = found.answer
    assert found.source == "egms_client" and found.reading == "ground_motion_before"
    assert found.attribution.startswith("EGMS")
    assert found.arguments["day"] == "2025-06-01"
    assert found.arguments["min_points"] == ev.MOTION_MIN_POINTS == 5
    assert a["tile"] == tile and a["as_of"] == "2025-06-01"
    assert a["points"] == 6 and a["points_used"] == 6 and a["reasons"] == []
    assert a["velocity_long"] == pytest.approx(-5.0, abs=1.5)
    assert a["velocity_before"] == pytest.approx(-20.0, abs=2.0)
    assert a["change"] < -10 and a["share_changed"] == 1.0
    assert a["window_last"] < "2025-06-01" <= a["series_last"]
    assert a["note"] == ev.MOTION_NOTE and "not a verdict" in a["note"]


async def test_nothing_after_the_day_is_read(tmp_path: Any) -> None:
    quiet, deep = tmp_path / "quiet", tmp_path / "deep"
    quiet.mkdir()
    deep.mkdir()
    _, _, as_of = _egms_table(quiet)
    _egms_table(deep, after=-500.0)
    one = await ev.ground_motion_before(LON, LAT, as_of, directory=quiet)
    two = await ev.ground_motion_before(LON, LAT, as_of, directory=deep)
    keys = ("velocity_before", "velocity_long", "change", "change_z", "acquisitions_before")
    assert [one.answer[k] for k in keys] == [two.answer[k] for k in keys]


async def test_too_few_points_is_none_with_its_reason(tmp_path: Any) -> None:
    _, _, as_of = _egms_table(tmp_path, points=2)
    found = await ev.ground_motion_before(LON, LAT, as_of, directory=tmp_path)
    assert found.answer["velocity_before"] is None
    assert found.answer["reasons"] == ["too_few_points"]
    looser = await ev.ground_motion_before(LON, LAT, as_of, min_points=2, directory=tmp_path)
    assert looser.answer["velocity_before"] is not None


async def test_a_day_after_the_release_has_no_acquisitions(tmp_path: Any) -> None:
    _egms_table(tmp_path)
    found = await ev.ground_motion_before(LON, LAT, "2026-11-20", directory=tmp_path)
    assert found.answer["velocity_before"] is None
    assert found.answer["reasons"] == ["too_few_acquisitions"]


async def test_the_newest_table_is_read_and_attributes_are_not_a_series(tmp_path: Any) -> None:
    from datetime import date

    _, tile, as_of = _egms_table(tmp_path, name="EGMS_L3_{tile}_100km_U_2020_2025_2.csv")
    (tmp_path / f"EGMS_L3_{tile}_100km_U_2019_2023_1.csv").write_text("broken\n")
    (tmp_path / f"EGMS_L3_{tile}_100km_U_2020_2025_3.attributes.csv").write_text("pid\n")
    found = await ev.ground_motion_before(LON, LAT, as_of, directory=tmp_path)
    assert found.answer["table"].endswith("2020_2025_2.csv")
    # A release asked by name; one not on the disk is not configured.
    with pytest.raises(SourceNotConfiguredError, match="egms init --tile"):
        await ev.ground_motion_before(
            LON, LAT, date(2025, 6, 1), release="2018-2022", directory=tmp_path
        )


async def test_attributes_only_say_how_to_fetch_the_series(tmp_path: Any) -> None:
    from egms_client.archive import tile_for_point, tile_id
    from egms_client.mosaic import lonlat_to_xy

    tile = tile_id(tile_for_point(*lonlat_to_xy(LON, LAT)))
    (tmp_path / f"EGMS_L3_{tile}_100km_U_2020_2025_1.csv").write_text("pid,easting,northing\n")
    with pytest.raises(SourceNotConfiguredError, match="--keep csv"):
        await ev.ground_motion_before(LON, LAT, "2025-06-01", directory=tmp_path)


async def test_a_missing_table_is_not_configured_and_left_out_of_gather(tmp_path: Any) -> None:
    with pytest.raises(SourceNotConfiguredError, match="--keep tiff --keep csv"):
        await ev.ground_motion_before(LON, LAT, "2025-06-01", directory=tmp_path)
    from contextlib import nullcontext

    async with _clients(egms_tables=lambda: nullcontext(tmp_path)) as clients:
        asks = [Ask("ground_motion_before", AT, {"day": "2025-06-01"}, cell=Cell("c", LON, LAT))]
        assert await gather(asks, clients=clients) == []


async def test_an_absent_tile_is_not_measured(tmp_path: Any) -> None:
    from egms_client.archive import tile_for_point, tile_id
    from egms_client.mosaic import lonlat_to_xy

    tile = tile_id(tile_for_point(*lonlat_to_xy(LON, LAT)))
    (tmp_path / f"EGMS_L3_{tile}_100km_U_2020_2025_absent").touch()
    found = await ev.ground_motion_before(LON, LAT, "2025-06-01", directory=tmp_path)
    assert found.answer["reasons"] == ["no_tile"] and found.answer["points"] == 0


async def test_ground_motion_before_in_a_plan_reads_as_of_the_ask(tmp_path: Any) -> None:
    from contextlib import nullcontext

    _, _, _ = _egms_table(tmp_path)
    at = datetime(2025, 6, 1, 1, tzinfo=UTC)
    async with _clients(egms_tables=lambda: nullcontext(tmp_path)) as clients:
        found = await gather(
            plan("x", [Cell("c", LON, LAT)], at=at, steps=[("ground_motion_before", 1, {})]),
            clients=clients,
        )
    assert found[0].arguments["day"] == "2025-06-01"
    assert found[0].answer["points_used"] == 6


def test_the_day_of_a_reading() -> None:
    from datetime import date, timedelta, timezone

    assert ev._day_of("2025-06-01") == date(2025, 6, 1)
    assert ev._day_of("2025-06-01T01:00:00+02:00") == date(2025, 5, 31)
    late = datetime(2025, 6, 1, 23, tzinfo=timezone(timedelta(hours=-3)))
    assert ev._day_of(late) == date(2025, 6, 2)
    with pytest.raises(ValueError, match="time zone"):
        ev._day_of(datetime(2025, 6, 1))


async def test_ground_motion_before_refuses_an_unknown_component(tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="component"):
        await ev.ground_motion_before(LON, LAT, "2025-06-01", component="N", directory=tmp_path)  # type: ignore[arg-type]


# ------------------------------------------------------ Copernicus EMS, one activation


def test_circle_is_a_closed_ring_at_the_radius() -> None:
    import math

    shape = ev.circle(LON, LAT, 5.0, sides=32)
    ring = shape["coordinates"][0]
    assert shape["type"] == "Polygon" and len(ring) == 33 and ring[0] == ring[-1]
    for lon, lat in ring:
        # haversine, km
        p1, p2 = math.radians(LAT), math.radians(lat)
        dp, dl = p2 - p1, math.radians(lon - LON)
        h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        assert 2 * 6371.0 * math.asin(math.sqrt(h)) == pytest.approx(5.0, rel=0.01)
    for bad in (0.0, -1.0, ev.MAX_RADIUS_KM + 1):
        with pytest.raises(ValueError, match="radius_km"):
            ev.circle(LON, LAT, bad)
    with pytest.raises(ValueError, match="not a point"):
        ev.circle(200.0, LAT, 1.0)


async def test_flood_water_over_a_place_and_around_a_point(monkeypatch: pytest.MonkeyPatch) -> None:
    import copernicus_ems.facts as ems

    seen: list[tuple[str, Any]] = []

    async def water(client: Any, code: str, place: Any) -> Any:
        seen.append((code, place))
        return {"activation_code": code, "covered": True, "attribution": ems.ATTRIBUTION}

    monkeypatch.setattr(ems, "water_over_a_place", water)
    square = {"type": "Polygon", "coordinates": [[[16, 38], [16.1, 38], [16.1, 38.1], [16, 38]]]}
    async with _clients() as clients:
        one = await ev.flood_water_over_place("EMSR800", square, clients=clients)
        two = await ev.flood_water_around("EMSR800", LON, LAT, 3.0, clients=clients)
    assert one.answer["covered"] is True and one.reading == "flood_water_over_place"
    assert one.arguments == {"code": "EMSR800", "place": "GeoJSON Polygon"}
    assert seen[0] == ("EMSR800", square)
    assert two.arguments == {"code": "EMSR800", "lon": LON, "lat": LAT, "radius_km": 3.0}
    assert seen[1][1] == ev.circle(LON, LAT, 3.0)
    assert one.attribution == two.attribution == ems.ATTRIBUTION.rstrip(".")


async def test_flood_water_needs_a_code_and_a_place() -> None:
    async with _clients() as clients:
        with pytest.raises(ValueError, match="activation code"):
            await ev.read_one("flood_water_over_place", Ask("x", AT, {}), clients=clients)
        with pytest.raises(ValueError, match="needs a place"):
            await ev.read_one(
                "flood_water_over_place", Ask("x", AT, {"code": "EMSR1"}), clients=clients
            )


async def test_flood_activation_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    import copernicus_ems.facts as ems

    async def summary(client: Any, code: str, *, hazard: str = "flood") -> Any:
        return {"code": code, "hazard": hazard, "products": [], "attribution": ems.ATTRIBUTION}

    monkeypatch.setattr(ems, "activation_summary", summary)
    async with _clients() as clients:
        found = await ev.flood_activation_summary("EMSR800", hazard="all", clients=clients)
        with pytest.raises(ValueError, match="hazard"):
            await ev.flood_activation_summary("EMSR800", hazard="drought", clients=clients)  # type: ignore[arg-type]
    assert found.answer == {
        "code": "EMSR800",
        "hazard": "all",
        "products": [],
        "attribution": ems.ATTRIBUTION,
    }
    assert found.arguments == {"code": "EMSR800", "hazard": "all"}
    assert found.source == "copernicus_ems"


def test_the_new_readings_match_the_libraries_signatures() -> None:
    import copernicus_ems.facts as ems
    from egms_client.asof import MotionBefore, Series

    def has(fn: Any, *names: str) -> None:
        params = inspect.signature(fn).parameters
        for n in names:
            assert n in params, (fn.__qualname__, n)

    has(ems.water_over_a_place, "ems", "code", "place")
    has(ems.activation_summary, "ems", "code", "hazard")
    has(
        Series.before,
        "cell",
        "as_of",
        "window_days",
        "min_points",
        "min_acquisitions",
        "min_history_days",
        "include_day",
        "z",
    )
    fields = set(MotionBefore.__dataclass_fields__)
    assert {"velocity_before", "velocity_long", "change", "change_z", "reasons"} <= fields
    assert ev.MOTION_MIN_HISTORY_DAYS >= __import__("egms_client.asof").asof.MIN_HISTORY_DAYS


async def test_land_cover_reads_a_box_around_the_cell_with_its_edition() -> None:
    _Explorer.asked.clear()
    cell = Cell("m", 9.19, 45.46)
    asks = [
        Ask("land_cover", AT, {}, cell=cell),
        Ask("land_cover", AT, {"layer": "HRL_WaterWetness_2018", "radius_m": 250}, cell=cell),
    ]
    async with _clients() as clients:
        sealed, water = await gather(asks, clients=clients)
    assert sealed.source == "imageserver_export" and "EEA" in sealed.attribution
    assert sealed.arguments == {
        "layer": "HRL_ImperviousnessDensity_2018",
        "lon": 9.19,
        "lat": 45.46,
        "radius_m": 500.0,
        "res": 20.0,
    }
    assert sealed.answer == {
        "layer": "HRL_ImperviousnessDensity_2018",
        "edition": "2018",
        "unit": "%",
        "mean": 41.2,
        "min": 0.0,
        "max": 100.0,
        "valid_fraction": 0.96,
        "pixels": 2500,
        "res_m": 20.0,
    }
    # A thematic layer: no unit, no valid range, the five largest classes; no
    # valid pixel is "not measured", never a mean of 0.
    assert water.answer["unit"] is None and water.answer["mean"] is None
    assert len(water.answer["classes"]) == 5
    (_, box, res, valid), (_, small, _, none) = _Explorer.asked
    assert valid == [0, 100] and none is None and res == 20.0
    west, south, east, north = box
    assert west < 9.19 < east and south < 45.46 < north
    assert abs((north - south) * 111_195 - 1000) < 5  # 2 x 500 m
    assert (small[3] - small[1]) < (north - south)


class _Run:
    """Stands for icon2i's Run: the rain of every hour at points, from a run of 00 UTC."""

    def __init__(self) -> None:
        from datetime import datetime as dt

        self.start = dt(2026, 12, 3, 0, tzinfo=UTC)
        self.asked: list[tuple[list[tuple[float, float]], Any, Any]] = []

    def hourly(self, points: list[tuple[float, float]], start: Any, end: Any) -> dict[Any, Any]:
        self.asked.append((points, start, end))
        if points[0][0] > 30:  # outside the grid
            return {start + timedelta(hours=k): [None] for k in range(1, 4)}
        if points[0][0] < 10:  # a dry place: crumbs of rounding
            return {start + timedelta(hours=k): [0.0001 * k] for k in range(1, 4)}
        return {start + timedelta(hours=k): [mm] for k, mm in enumerate([0.0, 2.5, 7.25, 1.0], 1)}


async def test_model_rain_sums_the_hours_after_the_time_of_the_assessment() -> None:
    from contextlib import asynccontextmanager

    run = _Run()

    @asynccontextmanager
    async def opened() -> Any:
        yield run

    cell = Cell("m", 15.29, 37.08)
    asks = [
        Ask("model_rain", AT, {"hours": 4}, cell=cell),
        Ask("model_rain", AT, {}, cell=Cell("far", 40.0, 10.0)),
    ]
    async with _clients(icon2i=opened) as clients:
        here, far = await gather(asks, clients=clients)
    start = AT.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    assert here.source == "icon2i" and "ItaliaMeteo" in here.attribution
    assert here.arguments == {"lon": 15.29, "lat": 37.08, "hours": 4, "from": start.isoformat()}
    assert here.answer == {
        "model": "ICON-2I",
        "run": "2026-12-03T00:00:00+00:00",
        "hours_covered": 4,
        "total_mm": 10.8,
        "max_hour_mm": 7.2,
        "max_hour_at": (start + timedelta(hours=3)).isoformat(),
        "kind": "forecast",
    }
    assert run.asked[0][2] - run.asked[0][1] == timedelta(hours=4)
    # Outside the grid: not said, never 0.
    assert far.answer["total_mm"] is None and far.answer["hours_covered"] == 0
    assert far.answer["max_hour_at"] is None


async def test_a_dry_day_has_no_wettest_hour() -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def opened() -> Any:
        yield _Run()

    async with _clients(icon2i=opened) as clients:
        (dry,) = await gather(
            [Ask("model_rain", AT, {}, cell=Cell("g", 8.9, 44.4))], clients=clients
        )
    assert dry.answer["total_mm"] == 0.0 and dry.answer["max_hour_at"] is None


async def test_model_rain_without_a_run_is_left_out() -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def none() -> Any:
        raise ev.SourceNotConfiguredError("MeteoHub lists no run of ICON-2I with TOT_PREC")
        yield  # pragma: no cover

    async with _clients(icon2i=none) as clients:
        found = await gather([Ask("model_rain", AT, {}, cell=CELLS[0])], clients=clients)
    assert found == []

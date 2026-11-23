import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs lifespan (loads artifacts)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["stations"] == 400


def test_dates(client):
    d = client.get("/dates").json()
    assert d["first"] == "2025-01-01" and d["last"] == "2025-02-28" and d["n_days"] == 59


def test_stations(client):
    s = client.get("/stations").json()
    assert len(s) == 400 and {"station_id", "station_name", "lat", "lng"} <= set(s[0])


def test_hourly_forecast(client):
    sid = client.get("/stations").json()[0]["station_id"]
    r = client.get("/forecast/hourly", params={"station_id": sid, "date": "2025-02-12"})
    assert r.status_code == 200
    pts = r.json()["points"]
    assert [p["hour"] for p in pts] == list(range(24))
    assert all(p["dep_forecast"] >= 0 and p["arr_forecast"] >= 0 for p in pts)


def test_rebalance_plan(client):
    r = client.get("/rebalance", params={"date": "2025-02-12", "window": "AM", "top_k": 10})
    assert r.status_code == 200
    j = r.json()
    assert len(j["restock"]) == 10 and len(j["remove"]) == 10
    # restock picks are the most negative forecasts, removals the most positive
    nets = [x["predicted_net"] for x in j["restock"]]
    assert nets == sorted(nets) and nets[0] < 0
    assert [x["predicted_net"] for x in j["remove"]] == sorted((x["predicted_net"] for x in j["remove"]), reverse=True)
    assert 0 <= j["backtest_hits_restock"] <= 10


def test_rebalance_map_covers_all_stations(client):
    r = client.get("/rebalance/map", params={"date": "2025-01-15", "window": "PM"})
    assert r.status_code == 200 and len(r.json()) == 400


def test_errors(client):
    assert client.get("/rebalance", params={"date": "2024-01-01"}).status_code == 404  # outside backtest
    assert client.get("/rebalance", params={"date": "not-a-date"}).status_code == 422
    assert client.get("/rebalance", params={"date": "2025-02-12", "window": "NOON"}).status_code == 422
    assert client.get("/rebalance", params={"date": "2025-02-12", "top_k": 0}).status_code == 422
    assert client.get("/forecast/hourly", params={"station_id": "nope", "date": "2025-02-12"}).status_code == 404


def test_model_info(client):
    j = client.get("/model-info").json()
    assert j["stations"] == 400 and j["rebalancing"] and j["hourly_departures"]
    assert len(j["rolling_hourly"]) == 6 and all(r["gain"] > 0 for r in j["rolling_hourly"])  # gain holds in every fold
    assert all(r["gain_fc"] > 0 for r in j["rolling_hourly"])  # ...also with realistic day-ahead forecast weather

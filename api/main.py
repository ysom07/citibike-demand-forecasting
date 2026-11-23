"""Citi Bike demand & rebalancing API.

Backtest mode: serves model forecasts for held-out dates (Jan-Feb 2025) next to what actually happened.
Forecasts are day-ahead: they use only information available 24h before each hour.

Run:  uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
SERVING = Path(os.environ.get("CITIBIKE_SERVING_DIR", ROOT / "results" / "serving"))
RESULTS = SERVING.parent
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    st = pd.read_parquet(SERVING / "stations.parquet")
    hr = pd.read_parquet(SERVING / "hourly_test.parquet")
    hr["date"] = hr.hour.dt.normalize()
    hr["h"] = hr.hour.dt.hour
    wt = pd.read_parquet(SERVING / "windows_test.parquet")
    wt["date"] = pd.to_datetime(wt["date"]).dt.normalize()
    STATE["stations"] = st.set_index("station_id")
    STATE["by_idx"] = st.set_index("station_idx")
    STATE["hourly"] = hr.set_index(["station_idx", "date"]).sort_index()
    STATE["windows"] = wt
    STATE["dates"] = sorted(wt["date"].unique())
    yield
    STATE.clear()


app = FastAPI(
    title="Citi Bike Demand & Rebalancing API",
    version="0.1.0",
    description="Day-ahead hourly demand forecasts and rush-hour rebalancing recommendations for the 400 busiest "
                "Citi Bike stations. Backtest mode over the held-out final weeks of the data window (never used for training).",
    lifespan=lifespan,
)


class Station(BaseModel):
    station_id: str
    station_name: str
    lat: float
    lng: float


class HourlyPoint(BaseModel):
    hour: int
    dep_forecast: float
    dep_baseline: float
    dep_actual: int
    arr_forecast: float
    arr_baseline: float
    arr_actual: int


class HourlyForecast(BaseModel):
    station_id: str
    station_name: str
    date: str
    points: list[HourlyPoint]


class StationNet(Station):
    predicted_net: float  # arrivals - departures over the window; negative = drains (needs bikes)
    baseline_net: float
    actual_net: float


class RebalancePlan(BaseModel):
    date: str
    window: Literal["AM", "PM"]
    top_k: int
    restock: list[StationNet]  # predicted to run low on bikes -> bring bikes
    remove: list[StationNet]  # predicted to fill up -> take bikes away
    backtest_hits_restock: int  # how many of the picks were truly among the K biggest drains
    backtest_hits_remove: int


def _check_date(d: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(d).normalize()
    except ValueError:
        raise HTTPException(422, f"Invalid date '{d}', use YYYY-MM-DD")
    if ts not in set(STATE["dates"]):
        raise HTTPException(404, f"No forecasts for {d}. Available: {STATE['dates'][0].date()} to {STATE['dates'][-1].date()}")
    return ts


def _window_frame(ts: pd.Timestamp, window: str) -> pd.DataFrame:
    wt = STATE["windows"]
    df = wt[(wt["date"] == ts) & (wt["window"] == window)].copy()
    meta = STATE["by_idx"]
    df["station_id"] = meta.loc[df.station_idx, "station_id"].values
    df["station_name"] = meta.loc[df.station_idx, "station_name"].values
    df["lat"] = meta.loc[df.station_idx, "lat"].values
    df["lng"] = meta.loc[df.station_idx, "lng"].values
    return df


def _rows(df: pd.DataFrame) -> list[StationNet]:
    return [StationNet(station_id=r.station_id, station_name=r.station_name, lat=r.lat, lng=r.lng,
                       predicted_net=round(float(r.pred_blend), 1), baseline_net=round(float(r.pred_naive4w), 1),
                       actual_net=float(r.y_net)) for r in df.itertuples()]


@app.get("/health")
def health():
    return {"status": "ok", "stations": len(STATE["stations"]), "dates": len(STATE["dates"])}


@app.get("/dates")
def dates():
    d = STATE["dates"]
    return {"first": str(d[0].date()), "last": str(d[-1].date()), "n_days": len(d)}


@app.get("/stations", response_model=list[Station])
def stations():
    s = STATE["stations"].reset_index()
    return [Station(station_id=r.station_id, station_name=r.station_name, lat=r.lat, lng=r.lng) for r in s.itertuples()]


@app.get("/forecast/hourly", response_model=HourlyForecast)
def hourly(station_id: str, date: str):
    if station_id not in STATE["stations"].index:
        raise HTTPException(404, f"Unknown station_id '{station_id}'")
    ts = _check_date(date)
    meta = STATE["stations"].loc[station_id]
    idx = int(STATE["by_idx"].index[STATE["by_idx"].station_id == station_id][0])
    d = STATE["hourly"].loc[(idx, ts)].sort_values("h")
    pts = [HourlyPoint(hour=int(r.h), dep_forecast=round(float(r.dep_pred_blend), 2), dep_baseline=round(float(r.dep_base), 2),
                       dep_actual=int(r.dep_actual), arr_forecast=round(float(r.arr_pred), 2),
                       arr_baseline=round(float(r.arr_base), 2), arr_actual=int(r.arr_actual)) for r in d.itertuples()]
    return HourlyForecast(station_id=station_id, station_name=meta.station_name, date=str(ts.date()), points=pts)


@app.get("/rebalance", response_model=RebalancePlan)
def rebalance(date: str, window: Literal["AM", "PM"] = "AM", top_k: int = Query(10, ge=1, le=100)):
    """AM = 06:00-10:00, PM = 16:00-20:00. Ranks stations by forecast net flow (arrivals - departures)."""
    ts = _check_date(date)
    df = _window_frame(ts, window)
    restock = df.sort_values("pred_blend").head(top_k)
    remove = df.sort_values("pred_blend", ascending=False).head(top_k)
    true_drain = set(df.sort_values("y_net").head(top_k).station_idx)
    true_fill = set(df.sort_values("y_net", ascending=False).head(top_k).station_idx)
    return RebalancePlan(date=str(ts.date()), window=window, top_k=top_k, restock=_rows(restock), remove=_rows(remove),
                         backtest_hits_restock=len(true_drain & set(restock.station_idx)),
                         backtest_hits_remove=len(true_fill & set(remove.station_idx)))


@app.get("/rebalance/map", response_model=list[StationNet])
def rebalance_map(date: str, window: Literal["AM", "PM"] = "AM"):
    """Forecast net flow for every station (for map views)."""
    return _rows(_window_frame(_check_date(date), window))


@app.get("/model-info")
def model_info():
    d = STATE["dates"]
    out = {"horizon": "day-ahead (inputs up to 24h before each hour)", "test_period": f"{d[0].date()} to {d[-1].date()}",
           "stations": len(STATE["stations"])}
    f = RESULTS / "rebalance2_metrics.csv"
    if f.exists():
        r = pd.read_csv(f)
        out["rebalancing"] = r[["window", "model", "net_MAE", "drain_P@20", "fill_P@20", "drain_capture@20", "fill_capture@20"]].round(3).to_dict("records")
    f = RESULTS / "rolling_hourly.csv"
    if f.exists():
        r = pd.read_csv(f)
        cols = ["fold", "MAE_baseline", "MAE_lightgbm", "gain", "ci_lo", "ci_hi", "gain_fc", "ci_lo_fc", "ci_hi_fc"]
        out["rolling_hourly"] = r[[c for c in cols if c in r.columns]].round(4).to_dict("records")  # *_fc = day-ahead forecast weather
    f = RESULTS / "v2_overall.csv"
    if f.exists():
        r = pd.read_csv(f)
        out["hourly_departures"] = r[r.split == "test"][["model", "MAE", "RMSE", "WAPE"]].round(4).to_dict("records")
    return out

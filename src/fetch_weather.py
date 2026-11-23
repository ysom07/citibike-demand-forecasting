"""Fetch hourly NYC weather from Open-Meteo.

Usage:
  python fetch_weather.py 2023-03-01 2025-02-28            # observed weather  -> data/processed/weather.parquet
  python fetch_weather.py 2023-03-01 2025-02-28 forecast   # day-ahead forecasts -> data/processed/weather_forecast.parquet

Forecast mode uses Open-Meteo's Previous Runs API (`*_previous_day1`: the forecast issued one day before the valid hour).
It is complete only from Feb 2024; earlier hours (and all non-temperature variables before then) are left empty.
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
VARS = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "relative_humidity_2m"]

start, end = sys.argv[1], sys.argv[2]
forecast = len(sys.argv) > 3 and sys.argv[3] == "forecast"
if forecast:
    base, hourly, out = "https://previous-runs-api.open-meteo.com/v1/forecast", [v + "_previous_day1" for v in VARS], PROC / "weather_forecast.parquet"
else:
    base, hourly, out = "https://archive-api.open-meteo.com/v1/archive", VARS, PROC / "weather.parquet"
params = {
    "latitude": 40.78, "longitude": -73.97,  # Central Park area
    "start_date": start, "end_date": end, "hourly": ",".join(hourly), "timezone": "America/New_York",
}
with urllib.request.urlopen(base + "?" + urllib.parse.urlencode(params), timeout=120) as r:
    h = json.load(r)["hourly"]
df = pd.DataFrame(h).rename(columns={"time": "hour"})
df.columns = [c.replace("_previous_day1", "") for c in df.columns]
df["hour"] = pd.to_datetime(df["hour"])
out.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out, index=False)
print(f"{'forecast' if forecast else 'observed'}: {len(df):,} hourly rows {df.hour.min()} -> {df.hour.max()}; nulls:\n{df.isna().sum()}")

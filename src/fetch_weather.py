"""Fetch hourly NYC weather from Open-Meteo.

Usage:
  python fetch_weather.py 2022-03-01 2025-02-28            # observed weather  -> data/processed/weather.parquet
  python fetch_weather.py 2022-03-01 2025-02-28 forecast   # day-ahead forecasts -> data/processed/weather_forecast.parquet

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
# Three points (Manhattan, Brooklyn, Queens/LaGuardia); the city weather is their hourly mean.
POINTS = [(40.78, -73.97), (40.68, -73.96), (40.77, -73.87)]
frames = []
for lat, lon in POINTS:
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": ",".join(hourly), "timezone": "America/New_York"}
    with urllib.request.urlopen(base + "?" + urllib.parse.urlencode(params), timeout=300) as r:
        h = json.load(r)["hourly"]
    f = pd.DataFrame(h).rename(columns={"time": "hour"})
    f.columns = [c.replace("_previous_day1", "") for c in f.columns]
    f["hour"] = pd.to_datetime(f["hour"])
    frames.append(f.set_index("hour"))
df = sum(frames[1:], frames[0]).div(len(frames)).reset_index()  # NaN stays NaN if any point is missing
out.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(out, index=False)
print(f"{'forecast' if forecast else 'observed'}: {len(df):,} hourly rows {df.hour.min()} -> {df.hour.max()}; nulls:\n{df.isna().sum()}")

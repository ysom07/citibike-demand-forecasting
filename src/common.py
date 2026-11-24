"""Shared data + feature setup (v2). Import with `from common import *`.

Same station set/order and split as train_eval.py so saved CNN weights stay valid.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
N_ST = 400
from pipeline_config import T0, T1, TEST_START, VAL_START, SELECT_END  # noqa: E402
MIN_T = 672
# Features / hyperparameters chosen on data before the first rolling fold (src/tune_config.py); None until that has been run.
import json  # noqa: E402
_tc = OUT / "tuned_config.json"
TUNED = json.loads(_tc.read_text()) if _tc.exists() else None

hours = pd.date_range(T0, T1, freq="h")
T = len(hours)
panel = duckdb.sql(
    f"select * from '{PROC}/panel_hourly.parquet' where hour >= '{T0}' and hour <= '{T1}'"
).df()
# The 400 stations are chosen from trips BEFORE the first rolling fold (and before validation), never from test days.
_sel_end = min(SELECT_END, VAL_START)
ids = panel[panel.hour < _sel_end].groupby("station_id").departures.sum().nlargest(N_ST).index.to_list()
sid = {s: i for i, s in enumerate(ids)}
p = panel[panel.station_id.isin(sid)]
_si = p.station_id.map(sid).values
_ti = ((p.hour - hours[0]).dt.total_seconds() // 3600).astype(int).values
D = np.zeros((N_ST, T), dtype=np.float32)
A = np.zeros((N_ST, T), dtype=np.float32)
D[_si, _ti] = p.departures.values
A[_si, _ti] = p.arrivals.values

st = pd.read_parquet(PROC / "stations.parquet").set_index("station_id").loc[ids]
lat, lng = st.lat.values.astype(np.float32), st.lng.values.astype(np.float32)

w = pd.read_parquet(PROC / "weather.parquet").set_index("hour").reindex(hours).ffill()
temp, prec, snow, wind, hum = (w[c].values.astype(np.float32) for c in
                               ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "relative_humidity_2m"])
prec3 = pd.Series(prec).rolling(3, min_periods=1).sum().values.astype(np.float32)
temp_s = pd.Series(temp)
temp7d = temp_s.rolling(168).mean().shift(24).values.astype(np.float32)  # mean of [t-191, t-24]
temp_d24 = (temp_s - temp_s.shift(24)).values.astype(np.float32)
prec24 = pd.Series(prec).rolling(24, min_periods=1).sum().values.astype(np.float32)

hol = USFederalHolidayCalendar().holidays(start=T0, end=T1)
is_hol = np.isin(hours.normalize(), hol).astype(np.float32)
hod, dow = hours.hour.values, hours.dayofweek.values

ts = np.arange(MIN_T, T)
S_idx = np.repeat(np.arange(N_ST), len(ts))
T_idx = np.tile(ts, N_ST)
y = D[S_idx, T_idx]
t_hours = hours[T_idx]
is_train = np.asarray(t_hours < VAL_START)
is_val = np.asarray((t_hours >= VAL_START) & (t_hours < TEST_START))
is_test = np.asarray(t_hours >= TEST_START)


def _cs(M):
    return np.concatenate([np.zeros((M.shape[0], 1), np.float32), np.cumsum(M, axis=1, dtype=np.float64).astype(np.float32)], axis=1)


cs = _cs(D)
city = D.sum(0, keepdims=True)
cs_city = _cs(city)


def lag(k, M=D):
    return M[S_idx, T_idx - k]


def roll_mean(end_lag, win):
    b, a = T_idx - end_lag, T_idx - end_lag - win + 1
    return (cs[S_idx, b + 1] - cs[S_idx, a]) / win


def city_roll(end_lag, win):
    b, a = T_idx - end_lag, T_idx - end_lag - win + 1
    return (cs_city[0, b + 1] - cs_city[0, a]) / win


feat = pd.DataFrame({
    "station": S_idx.astype(np.int32), "hour": hod[T_idx], "dow": dow[T_idx], "is_holiday": is_hol[T_idx],
    "temp": temp[T_idx], "precip": prec[T_idx], "precip_3h": prec3[T_idx], "snow": snow[T_idx],
    "wind": wind[T_idx], "humidity": hum[T_idx], "lat": lat[S_idx], "lng": lng[S_idx],
    "lag_24": lag(24), "lag_48": lag(48), "lag_72": lag(72), "lag_168": lag(168), "lag_336": lag(336),
    "mean_last_day": roll_mean(24, 24), "mean_last_week": roll_mean(24, 168),
})
feat["same_hour_4w"] = np.mean([lag(168 * k) for k in range(1, 5)], axis=0)
train_mean = pd.Series(y[is_train]).groupby(S_idx[is_train]).mean()
feat["station_mean"] = train_mean.reindex(range(N_ST)).values[S_idx]
BASE_COLS = list(feat.columns)

# ---- v2 features ----
feat["temp_anom"] = temp[T_idx] - temp7d[T_idx]          # colder/warmer than the past week
feat["temp_d24"] = temp_d24[T_idx]
feat["precip_24h"] = prec24[T_idx]
feat["arr_lag_24"] = lag(24, A)
feat["arr_lag_168"] = lag(168, A)
feat["arr_4w"] = np.mean([lag(168 * k, A) for k in range(1, 5)], axis=0)
feat["city_lag_24"] = city[0, T_idx - 24]
feat["city_trend"] = city_roll(24, 24) / (city_roll(24, 168) + 1.0)
feat["trend_week"] = feat.mean_last_week / (roll_mean(24 + 168, 336) + 0.05)
how = dow * 24 + hod
prof = np.zeros((N_ST, 168), np.float32)
_tr_s, _tr_t = S_idx[is_train], T_idx[is_train]
_df = pd.DataFrame({"s": _tr_s, "h": how[_tr_t], "y": y[is_train]}).groupby(["s", "h"]).y.mean()
prof[_df.index.get_level_values(0), _df.index.get_level_values(1)] = _df.values
feat["prof_how"] = prof[S_idx, how[T_idx]]
feat["prof_ratio"] = feat.prof_how / (feat.station_mean + 0.05)
ALL_COLS = list(feat.columns)

# ---- optional day-ahead FORECAST weather (data/processed/weather_forecast.parquet, see fetch_weather.py) ----
# Models are trained on observed weather; at evaluation time the weather features can be swapped for what a deployed
# system would really have: the forecast issued one day earlier. NaN where the archive has no forecast (before Feb 2024).
WEATHER_COLS = ["temp", "precip", "precip_3h", "snow", "wind", "humidity", "temp_anom", "temp_d24", "precip_24h"]
fc_raw, feat_fc = None, None
_fc_path = PROC / "weather_forecast.parquet"
if _fc_path.exists():
    _fw = pd.read_parquet(_fc_path).set_index("hour").reindex(hours)
    fc_raw = tuple(_fw[c].values.astype(np.float32) for c in
                   ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "relative_humidity_2m"])
    _t, _p = pd.Series(fc_raw[0]), pd.Series(fc_raw[1])
    _fc_hourly = {
        "temp": fc_raw[0], "precip": fc_raw[1], "precip_3h": _p.rolling(3, min_periods=1).sum().values,
        "snow": fc_raw[2], "wind": fc_raw[3], "humidity": fc_raw[4],
        "temp_anom": fc_raw[0] - _t.rolling(168).mean().shift(24).values, "temp_d24": (_t - _t.shift(24)).values,
        "precip_24h": _p.rolling(24, min_periods=1).sum().values}
    feat_fc = pd.DataFrame({k: np.asarray(v, dtype=np.float32)[T_idx] for k, v in _fc_hourly.items()})[WEATHER_COLS]

# ---- train on forecasts where they exist ----
# `feat_obs` keeps the observed weather (used to evaluate "observed weather" columns). Rows BEFORE the test period then get the
# day-ahead forecast wherever the archive has one (complete from Feb 2024), so the model learns from the same noisy inputs it
# will see in deployment; earlier rows keep observed weather. Set CITIBIKE_TRAIN_ON_FC=0 to disable.
import os  # noqa: E402
feat_obs = feat[WEATHER_COLS].copy()
TRAIN_ON_FC = feat_fc is not None and os.environ.get("CITIBIKE_TRAIN_ON_FC", "1") != "0"
if TRAIN_ON_FC:
    _use = (np.asarray(t_hours < TEST_START)) & feat_fc.notna().all(axis=1).values
    feat.loc[_use, WEATHER_COLS] = feat_fc.loc[_use, WEATHER_COLS].values
    print(f"[common] weather features = day-ahead forecast on {_use.sum():,} of {(t_hours < TEST_START).sum():,} pre-test rows", flush=True)


def metrics(name, pred, mask):
    e, yy = pred[mask] - y[mask], y[mask]
    pr = np.maximum(pred[mask], 1e-9)
    dev = 2 * np.sum(np.where(yy > 0, yy * np.log(np.maximum(yy, 1e-9) / pr), 0) - (yy - pr))
    return {"model": name, "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "WAPE": float(np.abs(e).sum() / yy.sum()), "poisson_dev": float(dev / mask.sum())}


# ---- CNN (architecture identical to train_eval.py; weights in results/cnn.pt) ----
Wn = 168
Dlog = torch.tensor(np.log1p(D))
_cov = np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                 np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), is_hol,
                 (temp - 10) / 12, np.log1p(prec), np.log1p(prec3), np.log1p(snow), wind / 15, hum / 100], axis=1).astype(np.float32)
cov_t = torch.tensor(_cov)
geo = torch.tensor(np.stack([(lat - lat.mean()) / lat.std(), (lng - lng.mean()) / lng.std()], 1))
_ar = torch.arange(Wn)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N_ST, 16)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU())
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(64 * 42, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(128 + 16 + 2 + _cov.shape[1], 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, s, t):
        win = Dlog[s[:, None], (t - 24 - (Wn - 1))[:, None] + _ar]
        h = self.proj(self.conv(win[:, None, :]))
        z = torch.cat([h, self.emb(s), geo[s], cov_t[t]], 1)
        return self.head(z).squeeze(1)


def cnn_predict(net, si, ti, bs=8192):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(si), bs):
            out.append(torch.exp(net(torch.tensor(si[i:i + bs]), torch.tensor(ti[i:i + bs]))).numpy())
    return np.concatenate(out)


print(f"[common] {N_ST} stations x {T}h; train/val/test = {is_train.sum():,}/{is_val.sum():,}/{is_test.sum():,}; "
      f"{len(BASE_COLS)} base + {len(ALL_COLS) - len(BASE_COLS)} new features", flush=True)

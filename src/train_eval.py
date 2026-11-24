"""Day-ahead hourly departures forecast per station: baselines vs LightGBM vs temporal CNN.

Setup: predict departures at hour t using only demand observed up to t-24 (day-ahead),
plus calendar and weather at t (weather forecasts are assumed available).
Time-based split: train < 2024-11-16 <= val < 2025-01-01 <= test.
"""
import json
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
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
MIN_T = 672  # need 4 weeks of history for same-hour averages
SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------- data ----------
hours = pd.date_range(T0, T1, freq="h")
T = len(hours)
panel = duckdb.sql(
    f"select * from '{PROC}/panel_hourly.parquet' where hour >= '{T0}' and hour <= '{T1}'"
).df()
ids = panel[panel.hour < min(SELECT_END, VAL_START)].groupby("station_id").departures.sum().nlargest(N_ST).index.to_list()  # same rule as common.py
sid = {s: i for i, s in enumerate(ids)}
p = panel[panel.station_id.isin(sid)]
D = np.zeros((N_ST, T), dtype=np.float32)
D[p.station_id.map(sid).values, ((p.hour - hours[0]).dt.total_seconds() // 3600).astype(int).values] = p.departures.values
print(f"{N_ST} stations x {T} hours; share of all departures covered: {p.departures.sum() / panel.departures.sum():.1%}")

st = pd.read_parquet(PROC / "stations.parquet").set_index("station_id").loc[ids]
lat, lng = st.lat.values.astype(np.float32), st.lng.values.astype(np.float32)

w = pd.read_parquet(PROC / "weather.parquet").set_index("hour").reindex(hours).ffill()
temp, prec, snow, wind, hum = (w[c].values.astype(np.float32) for c in
                               ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "relative_humidity_2m"])
prec3 = pd.Series(prec).rolling(3, min_periods=1).sum().values.astype(np.float32)

hol = USFederalHolidayCalendar().holidays(start=T0, end=T1)
is_hol = np.isin(hours.normalize(), hol).astype(np.float32)
hod, dow = hours.hour.values, hours.dayofweek.values

# ---------- samples ----------
ts = np.arange(MIN_T, T)
S_idx = np.repeat(np.arange(N_ST), len(ts))
T_idx = np.tile(ts, N_ST)
y = D[S_idx, T_idx]
t_hours = hours[T_idx]
is_train = t_hours < VAL_START
is_val = (t_hours >= VAL_START) & (t_hours < TEST_START)
is_test = t_hours >= TEST_START
print(f"samples train/val/test: {is_train.sum():,}/{is_val.sum():,}/{is_test.sum():,}")

cs = np.concatenate([np.zeros((N_ST, 1), np.float32), np.cumsum(D, axis=1, dtype=np.float64).astype(np.float32)], axis=1)


def lag(k):
    return D[S_idx, T_idx - k]


def roll_mean(end_lag, win):
    b, a = T_idx - end_lag, T_idx - end_lag - win + 1
    return (cs[S_idx, b + 1] - cs[S_idx, a]) / win


feat = pd.DataFrame({
    "station": S_idx.astype(np.int32), "hour": hod[T_idx], "dow": dow[T_idx], "is_holiday": is_hol[T_idx],
    "temp": temp[T_idx], "precip": prec[T_idx], "precip_3h": prec3[T_idx], "snow": snow[T_idx],
    "wind": wind[T_idx], "humidity": hum[T_idx], "lat": lat[S_idx], "lng": lng[S_idx],
    "lag_24": lag(24), "lag_48": lag(48), "lag_72": lag(72), "lag_168": lag(168), "lag_336": lag(336),
    "mean_last_day": roll_mean(24, 24), "mean_last_week": roll_mean(24, 168),
})
feat["same_hour_4w"] = np.mean([lag(168 * k) for k in range(1, 5)], axis=0)
# station-level mean demand computed on TRAIN only (no leakage)
train_mean = pd.Series(y[is_train]).groupby(S_idx[is_train]).mean()
feat["station_mean"] = train_mean.reindex(range(N_ST)).values[S_idx]


def metrics(name, pred, mask):
    e, yy = pred[mask] - y[mask], y[mask]
    dev = 2 * np.sum(np.where(yy > 0, yy * np.log(np.maximum(yy, 1e-9) / np.maximum(pred[mask], 1e-9)), 0) - (yy - pred[mask]))
    r = {"model": name, "MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
         "WAPE": float(np.abs(e).sum() / yy.sum()), "poisson_dev": float(dev / mask.sum())}
    return r


results, preds = [], {}

# ---------- baselines ----------
preds["naive_lag168"] = feat.lag_168.values
preds["naive_4wk_same_hour"] = feat.same_hour_4w.values
preds["naive_lag24"] = feat.lag_24.values

# ---------- LightGBM ----------
t = time.time()
cols = [c for c in feat.columns]
params = dict(objective="poisson", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0,
              num_threads=8, verbose=-1, seed=SEED)
dtr = lgb.Dataset(feat.loc[is_train, cols], y[is_train], categorical_feature=["station"])
dva = lgb.Dataset(feat.loc[is_val, cols], y[is_val], reference=dtr)
gbm = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
preds["lightgbm"] = gbm.predict(feat[cols], num_iteration=gbm.best_iteration)
print(f"LightGBM best_iter={gbm.best_iteration} in {time.time() - t:.0f}s")
imp = pd.Series(gbm.feature_importance("gain"), index=cols).sort_values(ascending=False)
print("top features (gain):\n", (imp / imp.sum()).head(10).round(3).to_string())

# ---------- temporal CNN ----------
t = time.time()
torch.set_num_threads(8)
W = 168
Dlog = torch.tensor(np.log1p(D))
cov = np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), is_hol,
                (temp - 10) / 12, np.log1p(prec), np.log1p(prec3), np.log1p(snow), wind / 15, hum / 100], axis=1).astype(np.float32)
cov_t = torch.tensor(cov)
geo = torch.tensor(np.stack([(lat - lat.mean()) / lat.std(), (lng - lng.mean()) / lng.std()], 1))
ar = torch.arange(W)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N_ST, 16)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU())
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(64 * 42, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(128 + 16 + 2 + cov.shape[1], 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, s, t):
        win = Dlog[s[:, None], (t - 24 - (W - 1))[:, None] + ar]  # (B, W) ends at t-24
        h = self.proj(self.conv(win[:, None, :]))
        z = torch.cat([h, self.emb(s), geo[s], cov_t[t]], 1)
        return self.head(z).squeeze(1)  # log-rate


def batches(si, ti, bs, shuffle):
    order = np.random.permutation(len(si)) if shuffle else np.arange(len(si))
    for i in range(0, len(order), bs):
        j = order[i:i + bs]
        yield torch.tensor(si[j]), torch.tensor(ti[j]), torch.tensor(D[si[j], ti[j]])


def predict(net, si, ti):
    net.eval()
    out = []
    with torch.no_grad():
        for s, tt, _ in batches(si, ti, 8192, False):
            out.append(torch.exp(net(s, tt)).numpy())
    return np.concatenate(out)


net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
EPOCHS, PER_EPOCH = 8, 500_000
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (PER_EPOCH // 2048 + 1))
loss_fn = nn.PoissonNLLLoss(log_input=True)
tr_s, tr_t = S_idx[is_train], T_idx[is_train]
va_s, va_t = S_idx[is_val], T_idx[is_val]
best, best_state = 1e9, None
for ep in range(EPOCHS):
    net.train()
    sel = np.random.choice(len(tr_s), PER_EPOCH, replace=False)
    tot = 0
    for s, tt, yy in batches(tr_s[sel], tr_t[sel], 2048, True):
        opt.zero_grad()
        loss = loss_fn(net(s, tt), yy)
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item() * len(s)
    vp = predict(net, va_s, va_t)
    vmae = np.abs(vp - y[is_val]).mean()
    print(f"epoch {ep + 1}: train_nll={tot / PER_EPOCH:.4f} val_MAE={vmae:.4f}")
    if vmae < best:
        best, best_state = vmae, {k: v.clone() for k, v in net.state_dict().items()}
net.load_state_dict(best_state)
nn_pred = np.zeros(len(y), np.float32)
msk = is_val | is_test
nn_pred[msk] = predict(net, S_idx[msk], T_idx[msk])
preds["temporal_cnn"] = nn_pred
print(f"CNN done in {time.time() - t:.0f}s, best val MAE {best:.4f}")

# ---------- evaluation ----------
for split, mask in [("val", is_val), ("test", is_test)]:
    for name, pr in preds.items():
        if name == "temporal_cnn" and split not in ("val", "test"):
            continue
        r = metrics(name, pr, mask)
        r["split"] = split
        results.append(r)
res = pd.DataFrame(results)
print("\n=== OVERALL ===")
print(res.round(4).to_string(index=False))

seg = {"weekday": dow[T_idx] < 5, "weekend": dow[T_idx] >= 5,
       "rain (>=0.5mm)": prec[T_idx] >= 0.5, "snow (>0)": snow[T_idx] > 0,
       "rush 7-9 & 17-19": np.isin(hod[T_idx], [7, 8, 9, 17, 18, 19])}
rows = []
for sname, sm in seg.items():
    m = is_test & sm
    for name in ["naive_lag168", "naive_4wk_same_hour", "lightgbm", "temporal_cnn"]:
        r = metrics(name, preds[name], m)
        rows.append({"segment": sname, "n": int(m.sum()), **r})
segdf = pd.DataFrame(rows)
print("\n=== TEST BY SEGMENT (MAE / WAPE) ===")
print(segdf.pivot(index="segment", columns="model", values="MAE").round(3).to_string())

res.to_csv(OUT / "overall_metrics.csv", index=False)
segdf.to_csv(OUT / "segment_metrics.csv", index=False)
imp.to_csv(OUT / "lgbm_importance.csv")
pd.DataFrame({"station": S_idx[is_test], "hour": t_hours[is_test], "y": y[is_test],
              **{k: v[is_test] for k, v in preds.items()}}).to_parquet(OUT / "test_predictions.parquet")
gbm.save_model(str(OUT / "lgbm.txt"))
torch.save(net.state_dict(), OUT / "cnn.pt")
pd.Series(ids).to_csv(OUT / "station_ids.csv", index=False, header=["station_id"])
print("saved to", OUT)

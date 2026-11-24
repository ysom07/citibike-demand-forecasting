"""Ablation: how much of the gain over the 4-week baseline depends on weather?

The backtest feeds OBSERVED weather for the forecast hour. A real day-ahead system would only have a weather FORECAST,
which is noisier. Dropping weather entirely gives a lower bound on what the model can do without it, so
(gain with weather) - (gain without weather) bounds how much weather-forecast error could cost.
Same split, same LightGBM settings (single seed), same test days as improve.py.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from common import *  # noqa

NOPROF = [c for c in ALL_COLS if c not in ("prof_how", "prof_ratio")]
WEATHER = ["temp", "precip", "precip_3h", "snow", "wind", "humidity", "temp_anom", "temp_d24", "precip_24h"]
assert TUNED is not None, "run `python src/tune_config.py` first"
if TUNED["hourly"]["feature_set"] == "v1":
    NOPROF = BASE_COLS  # the tuned feature set
PARAMS = {**dict(objective="poisson", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.8,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, num_threads=8, verbose=-1, seed=0),
          **TUNED["hourly"]["params"]}
day = np.asarray(t_hours[is_test].normalize())
days, inv = np.unique(day, return_inverse=True)
yt, base = y[is_test], feat.same_hour_4w.values[is_test]
sb = np.bincount(inv, weights=np.abs(base - yt))
cnt = np.bincount(inv).astype(float)
rng = np.random.default_rng(0)
idx = rng.integers(0, len(days), size=(2000, len(days)))
res = {}
for tag, cols in [("with weather", NOPROF), ("NO weather", [c for c in NOPROF if c not in WEATHER])]:
    t0 = time.time()
    dtr = lgb.Dataset(feat.loc[is_train, cols], y[is_train], categorical_feature=["station"])
    dva = lgb.Dataset(feat.loc[is_val, cols], y[is_val], reference=dtr)
    g = lgb.train(PARAMS, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    p = g.predict(feat.loc[is_test, cols], num_iteration=g.best_iteration)
    sm = np.bincount(inv, weights=np.abs(p - yt))
    gain = 1 - sm.sum() / sb.sum()
    boot = 1 - (sm[idx].sum(1) / cnt[idx].sum(1)) / (sb[idx].sum(1) / cnt[idx].sum(1))
    res[tag] = (sm, gain)
    print(f"{tag:13s} iters={g.best_iteration:4d} test MAE={sm.sum() / cnt.sum():.4f}  gain vs baseline {100 * gain:.1f}% "
          f"[{100 * np.percentile(boot, 2.5):.1f}, {100 * np.percentile(boot, 97.5):.1f}]  ({time.time() - t0:.0f}s)", flush=True)
a, b = res["with weather"][0], res["NO weather"][0]
d = 1 - (a[idx].sum(1) / cnt[idx].sum(1)) / (b[idx].sum(1) / cnt[idx].sum(1))
print(f"\nweather's own contribution (MAE reduction of 'with' vs 'no weather'): {100 * (1 - a.sum() / b.sum()):.1f}% "
      f"[{100 * np.percentile(d, 2.5):.1f}, {100 * np.percentile(d, 97.5):.1f}]")
print("done", flush=True)

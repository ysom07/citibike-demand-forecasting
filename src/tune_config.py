"""Choose features and hyperparameters using ONLY data before the first rolling-backtest fold (Sep 2024).

Why: earlier versions tuned on Nov-Dec 2024 validation days, which overlap the Nov/Dec rolling folds. Here the choices are made on
train = start of data .. 2024-06-14, validation = 2024-06-15 .. 2024-07-31 (Aug 2024 is a hold-out report); dates shown are for the default window, and written to
results/tuned_config.json. improve.py, rebalance2.py and rolling_backtest.py read that file.

It re-launches itself with the tuning split in the environment, so just run:  python src/tune_config.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if os.environ.get("_TUNE_CHILD") != "1":
    # Tuning window, derived from the pipeline window so it also works when the window rolls forward (CITIBIKE_ROLLING=1).
    # With the default window: data up to 2024-08-31, validation 2024-06-15 .. 2024-07-31, August 2024 is a hold-out.
    import pandas as pd
    sys.path.insert(0, str(HERE))
    from pipeline_config import SELECT_END, START
    tune_end = SELECT_END                       # = first rolling fold start - 1 day
    val_start, holdout = tune_end - pd.Timedelta(days=77), tune_end - pd.Timedelta(days=30)
    env = {**os.environ, "_TUNE_CHILD": "1", "CITIBIKE_ROLLING": "0", "CITIBIKE_START": f"{START:%Y-%m-%d}",
           "CITIBIKE_END": f"{tune_end:%Y-%m-%d}", "CITIBIKE_VAL_START": f"{val_start:%Y-%m-%d}",
           "CITIBIKE_TEST_START": f"{holdout:%Y-%m-%d}", "CITIBIKE_SELECT_END": f"{val_start:%Y-%m-%d}"}
    sys.exit(subprocess.call([sys.executable, str(HERE / "tune_config.py")], env=env))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
from windows import *  # noqa: E402,F403  (also brings in everything from common)

print(f"tuning split: train < {VAL_START:%Y-%m-%d} <= val < {TEST_START:%Y-%m-%d} <= holdout", flush=True)
NOPROF = [c for c in ALL_COLS if c not in ("prof_how", "prof_ratio")]
NOPROF_NOSM = [c for c in NOPROF if c != "station_mean"]  # rolling folds exclude station_mean; tune with the same set
FEATSETS = {"v1": [c for c in BASE_COLS if c != "station_mean"], "v2": NOPROF_NOSM}
GRID = {"default": {}, "big_leaves": dict(num_leaves=255, min_data_in_leaf=100, learning_rate=0.05),
        "regularised": dict(num_leaves=127, min_data_in_leaf=400, learning_rate=0.05, feature_fraction=0.6)}
BASE_P = dict(objective="poisson", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, num_threads=8, verbose=-1, seed=0)


def poisson_dev(p, yy):
    p = np.clip(p, 1e-6, None)
    return float(np.mean(2 * (np.where(yy > 0, yy * np.log(np.where(yy > 0, yy, 1) / p), 0) - (yy - p))))


best = (1e9, None, None)
for fs, cols in FEATSETS.items():
    for gname, over in GRID.items():
        P = {**BASE_P, **over}
        dtr = lgb.Dataset(feat.loc[is_train, cols], y[is_train], categorical_feature=["station"])
        dva = lgb.Dataset(feat.loc[is_val, cols], y[is_val], reference=dtr)
        g = lgb.train(P, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        pv = g.predict(feat.loc[is_val, cols], num_iteration=g.best_iteration)
        dev, mae = poisson_dev(pv, y[is_val]), float(np.abs(pv - y[is_val]).mean())
        print(f"hourly  feats={fs:3s} grid={gname:12s} iters={g.best_iteration:4d} val dev={dev:.4f} MAE={mae:.4f}", flush=True)
        if dev < best[0]:
            best = (dev, fs, gname)
print(f"best hourly: feats={best[1]} grid={best[2]} (val dev {best[0]:.4f})", flush=True)

# ---- window-level (rush-hour net flow) model: objective and station id ----
tr, va = W.split == "train", W.split == "val"
no_station = [c for c in FEATS if c != "station"]
WC = {"l2_station": (FEATS, "regression"), "l2": (no_station, "regression"), "huber": (no_station, "huber"),
      "l1": (no_station, "regression_l1")}
wbest = (1e9, None)
for name, (cols, obj) in WC.items():
    P = dict(objective=obj, learning_rate=0.03, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.7, bagging_fraction=0.8,
             bagging_freq=1, lambda_l2=10.0, num_threads=8, verbose=-1, seed=0, **({"alpha": 10.0} if obj == "huber" else {}))
    dtr = lgb.Dataset(W.loc[tr, cols], W.y_net[tr], categorical_feature=["station"] if "station" in cols else "auto")
    dva = lgb.Dataset(W.loc[va, cols], W.y_net[va], reference=dtr)
    g = lgb.train(P, dtr, 4000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    mae = float(np.abs(g.predict(W.loc[va, cols], num_iteration=g.best_iteration) - W.y_net[va]).mean())
    print(f"window  {name:11s} iters={g.best_iteration:4d} val net MAE={mae:.4f}", flush=True)
    if mae < wbest[0]:
        wbest = (mae, name)
print(f"best window model: {wbest[1]} (val net MAE {wbest[0]:.4f})", flush=True)

out = {"tuned_on": f"train < {VAL_START:%Y-%m-%d}, validation {VAL_START:%Y-%m-%d} to {TEST_START - pd.Timedelta(days=1):%Y-%m-%d}",
       "hourly": {"feature_set": best[1], "grid": best[2], "params": GRID[best[2]]},
       "window": {"variant": wbest[1]}}
(OUT / "tuned_config.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))

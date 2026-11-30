"""Rolling-origin (expanding-window) backtest: does the gain over the 4-week baseline hold across months?

Six folds; each tests one calendar month (Sep 2024 ... Feb 2025) with a model trained ONLY on data before it:
  train = everything up to 14 days before the test month, validation = those last 14 days (early stopping only).
Hourly departures: LightGBM vs the 4-week same-hour baseline.
Rebalancing: direct net-flow model vs the 4-week baseline, top-20 precision for the morning and evening rush.
`station_mean` (a statistic computed on the global training split) is excluded so no fold sees its own future.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from windows import *  # noqa  (also brings in everything from common)

# The last six calendar months of the data window (default window: Sep 2024 ... Feb 2025).
_last = pd.Timestamp(T1).normalize().replace(day=1)
FOLD_STARTS = list(pd.date_range(_last - pd.DateOffset(months=5), _last, freq="MS"))
FOLD_ENDS = FOLD_STARTS[1:] + [_last + pd.DateOffset(months=1)]
FEATS_H = [c for c in (BASE_COLS if TUNED["hourly"]["feature_set"] == "v1" else ALL_COLS)
           if c not in ("prof_how", "prof_ratio", "station_mean")] if TUNED else None
FEATS_W = FEATS if TUNED["window"]["variant"] == "l2_station" else [c for c in FEATS if c != "station"]
assert TUNED is not None, "run `python src/tune_config.py` first"
_hp = dict(learning_rate=0.08, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.8)  # same base as tune_config.py
_hp.update({{"leaves": "num_leaves", "min_data": "min_data_in_leaf", "lr": "learning_rate", "ff": "feature_fraction"}.get(k, k): v
            for k, v in TUNED["hourly"]["params"].items()})
PARAMS_H = dict(objective="poisson", bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, num_threads=8, verbose=-1, seed=0, **_hp)
_wobj = {"l2_station": "regression", "l2": "regression", "huber": "huber", "l1": "regression_l1"}[TUNED["window"]["variant"]]
PARAMS_W = dict(objective=_wobj, learning_rate=0.03, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.7,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=8, verbose=-1, seed=0,
                **({"alpha": 10.0} if _wobj == "huber" else {}))
WCOLS_H = [c for c in WEATHER_COLS if c in FEATS_H]  # the tuned feature set may not contain every weather feature
K = 20
rng = np.random.default_rng(0)

th = t_hours.values
day_of_sample = np.asarray(t_hours.normalize())
wdate = dates_all[W.di.values].values
base_h = feat.same_hour_4w.values

hourly_rows, rebal_rows = [], []
pool_h = []  # per-day (date, sum|err| model, sum|err| baseline, n)
pool_r = {}  # (window, side, model) -> list of per-day precision


def boot_gain(sum_m, sum_b, cnt, B=2000):
    idx = rng.integers(0, len(cnt), size=(B, len(cnt)))
    g = 1 - (sum_m[idx].sum(1) / cnt[idx].sum(1)) / (sum_b[idx].sum(1) / cnt[idx].sum(1))
    return np.percentile(g, [2.5, 97.5])


def topk_prec(pred, truth, side):
    sgn = 1 if side == "drain" else -1  # drain = most NEGATIVE net first (ascending sort); fill = most positive first
    out = np.zeros(len(pred))
    for d in range(len(pred)):
        a = set(np.argsort(sgn * pred[d])[:K])
        b = set(np.argsort(sgn * truth[d])[:K])
        out[d] = len(a & b) / K
    return out


for ts, te in zip(FOLD_STARTS, FOLD_ENDS):
    t0 = time.time()
    vs = ts - pd.Timedelta(days=14)
    fold = f"{ts:%Y-%m}"
    trm = th < vs.to_datetime64()
    vam = (th >= vs.to_datetime64()) & (th < ts.to_datetime64())
    tem = (th >= ts.to_datetime64()) & (th < te.to_datetime64())

    # ---- hourly departures ----
    dtr = lgb.Dataset(feat.loc[trm, FEATS_H], y[trm], categorical_feature=["station"])
    dva = lgb.Dataset(feat.loc[vam, FEATS_H], y[vam], reference=dtr)
    g = lgb.train(PARAMS_H, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    Xt = feat.loc[tem, FEATS_H].copy()
    Xt[WCOLS_H] = feat_obs.loc[tem, WCOLS_H].values  # "observed weather" evaluation uses the true weather
    pm = g.predict(Xt, num_iteration=g.best_iteration)
    Xf = Xt.copy()  # same model, but the weather inputs are the day-ahead FORECAST (what a deployed system would have)
    Xf[WCOLS_H] = feat_fc.loc[tem, WCOLS_H].values
    pf = g.predict(Xf, num_iteration=g.best_iteration)
    yt, pb = y[tem], base_h[tem]
    days, inv = np.unique(day_of_sample[tem], return_inverse=True)
    sm, sb = np.bincount(inv, weights=np.abs(pm - yt)), np.bincount(inv, weights=np.abs(pb - yt))
    sf = np.bincount(inv, weights=np.abs(pf - yt))
    cnt = np.bincount(inv).astype(float)
    lo, hi = boot_gain(sm, sb, cnt)
    lof, hif = boot_gain(sf, sb, cnt)
    mae_m, mae_b, mae_f = sm.sum() / cnt.sum(), sb.sum() / cnt.sum(), sf.sum() / cnt.sum()
    hourly_rows.append({"fold": fold, "train_rows": int(trm.sum()), "iters": g.best_iteration, "MAE_baseline": mae_b,
                        "MAE_lightgbm": mae_m, "gain": 1 - mae_m / mae_b, "ci_lo": lo, "ci_hi": hi,
                        "MAE_lightgbm_fc": mae_f, "gain_fc": 1 - mae_f / mae_b, "ci_lo_fc": lof, "ci_hi_fc": hif,
                        "WAPE_baseline": sb.sum() / yt.sum(), "WAPE_lightgbm": sm.sum() / yt.sum()})
    pool_h.append(pd.DataFrame({"day": days, "m": sm, "b": sb, "f": sf, "n": cnt}))
    print(f"[{fold}] hourly MAE baseline {mae_b:.3f} -> lightgbm {mae_m:.3f} (observed wx) / {mae_f:.3f} (forecast wx)  "
          f"gain {100 * (1 - mae_m / mae_b):.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] / {100 * (1 - mae_f / mae_b):.1f}% "
          f"[{100 * lof:.1f}, {100 * hif:.1f}]  ({g.best_iteration} iters, {time.time() - t0:.0f}s)", flush=True)

    # ---- rebalancing: direct net-flow model ----
    wtr, wva, wte = wdate < vs.to_datetime64(), (wdate >= vs.to_datetime64()) & (wdate < ts.to_datetime64()), \
        (wdate >= ts.to_datetime64()) & (wdate < te.to_datetime64())
    wd = lgb.Dataset(W.loc[wtr, FEATS_W], W.y_net[wtr])
    wv = lgb.Dataset(W.loc[wva, FEATS_W], W.y_net[wva], reference=wd)
    gw = lgb.train(PARAMS_W, wd, 4000, valid_sets=[wv], callbacks=[lgb.early_stopping(100, verbose=False)])
    Xo = W.loc[wte, FEATS_W].copy()
    Xo[WINDOW_WEATHER_COLS] = W_obs.loc[wte, WINDOW_WEATHER_COLS].values
    W.loc[wte, "pred_roll"] = gw.predict(Xo, num_iteration=gw.best_iteration)
    Xw = W.loc[wte, FEATS_W].copy()
    Xw[WINDOW_WEATHER_COLS] = WFC.loc[wte, WINDOW_WEATHER_COLS].values  # forecast weather for the same rows
    W.loc[wte, "pred_roll_fc"] = gw.predict(Xw, num_iteration=gw.best_iteration)
    di0 = W.di[wte].min()
    nd = W.di[wte].max() - di0 + 1
    for wi, wname in enumerate(WIN):
        m = wte & (W.win == wi)
        idx_d, idx_s = W.di[m].values - di0, W.station[m].values
        truth = np.full((nd, N_ST), np.nan)
        truth[idx_d, idx_s] = W.y_net[m].values
        row = {"fold": fold, "window": wname}
        for mname, col in [("baseline", "nw_4w"), ("direct", "pred_roll"), ("direct_fc", "pred_roll_fc")]:
            pr = np.full((nd, N_ST), np.nan)
            pr[idx_d, idx_s] = W.loc[m, col].values
            row[f"net_MAE_{mname}"] = np.abs(pr - truth).mean()
            for side in ("drain", "fill"):
                p = topk_prec(pr, truth, side)
                row[f"{side}_P@{K}_{mname}"] = p.mean()
                pool_r.setdefault((wname, side, mname), []).append(p)
        rebal_rows.append(row)
    print(f"[{fold}] rebalancing done ({time.time() - t0:.0f}s total)", flush=True)

# ---------- summary ----------
pd.set_option("display.width", 250)
H = pd.DataFrame(hourly_rows)
allh = pd.concat(pool_h)
lo, hi = boot_gain(allh.m.values, allh.b.values, allh.n.values)
pooled_gain = 1 - allh.m.sum() / allh.b.sum()
print("\n=== HOURLY DEPARTURES, rolling-origin (LightGBM vs 4-week same-hour baseline) ===")
print(H[["fold", "train_rows", "MAE_baseline", "MAE_lightgbm", "gain", "ci_lo", "ci_hi",
         "MAE_lightgbm_fc", "gain_fc", "ci_lo_fc", "ci_hi_fc"]].round(3).to_string(index=False))
print(f"\nPOOLED over {len(allh)} test days (observed weather): MAE gain {100 * pooled_gain:.1f}%  95% CI [{100 * lo:.1f}, {100 * hi:.1f}]; "
      f"folds with gain > 0: {(H.gain > 0).sum()}/{len(H)}; min {100 * H.gain.min():.1f}%, max {100 * H.gain.max():.1f}%")
lof, hif = boot_gain(allh.f.values, allh.b.values, allh.n.values)
print(f"POOLED with day-ahead FORECAST weather: MAE gain {100 * (1 - allh.f.sum() / allh.b.sum()):.1f}%  95% CI "
      f"[{100 * lof:.1f}, {100 * hif:.1f}]; folds with gain > 0: {(H.gain_fc > 0).sum()}/{len(H)}; "
      f"min {100 * H.gain_fc.min():.1f}%, max {100 * H.gain_fc.max():.1f}%")
H.to_csv(OUT / "rolling_hourly.csv", index=False)

R = pd.DataFrame(rebal_rows)
print("\n=== REBALANCING, rolling-origin (direct net-flow model vs 4-week baseline) ===")
print(R.groupby("window")[["net_MAE_baseline", "net_MAE_direct", "net_MAE_direct_fc", "drain_P@20_baseline", "drain_P@20_direct",
                           "drain_P@20_direct_fc", "fill_P@20_baseline", "fill_P@20_direct", "fill_P@20_direct_fc"]].mean().round(3).T.to_string())
print("\nper fold (net-flow MAE baseline -> direct observed wx -> direct forecast wx):")
print(R[["fold", "window", "net_MAE_baseline", "net_MAE_direct", "net_MAE_direct_fc"]].round(3).to_string(index=False))
R.to_csv(OUT / "rolling_rebalance.csv", index=False)
for tag in ("direct", "direct_fc"):
    print(f"\nPOOLED top-20 precision difference ({tag} - baseline), bootstrap over test days (95% CI):")
    for wname in WIN:
        for side in ("drain", "fill"):
            a = np.concatenate(pool_r[(wname, side, tag)])
            b = np.concatenate(pool_r[(wname, side, "baseline")])
            idx = rng.integers(0, len(a), size=(2000, len(a)))
            d_ = a[idx].mean(1) - b[idx].mean(1)
            l, h = np.percentile(d_, [2.5, 97.5])
            print(f"{wname} {side:5s}: {a.mean() - b.mean():+.3f} [{l:+.3f}, {h:+.3f}] {'*' if l > 0 else ''}")
print("done", flush=True)

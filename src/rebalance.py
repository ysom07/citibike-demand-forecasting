"""Rebalancing evaluation: forecast net flow (arrivals - departures) per station over rush windows,
rank stations likely to DRAIN (run out of bikes) or FILL (run out of docks), and score top-K picks.

Inventory is not observable from trip data, so net flow over a window is the proxy for imbalance.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from common import *  # noqa
from sklearn.metrics import roc_auc_score

# ---------- arrivals model (same recipe as departures LightGBM v2) ----------
NOPROF = [c for c in ALL_COLS if c not in ("prof_how", "prof_ratio")]
yA = A[S_idx, T_idx]
t0 = time.time()
params = dict(objective="poisson", learning_rate=0.05, num_leaves=127, min_data_in_leaf=400, feature_fraction=0.6,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, num_threads=8, verbose=-1, seed=0)
dtr = lgb.Dataset(feat.loc[is_train, NOPROF], yA[is_train], categorical_feature=["station"])
dva = lgb.Dataset(feat.loc[is_val, NOPROF], yA[is_val], reference=dtr)
gA = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
predA_all = gA.predict(feat[NOPROF], num_iteration=gA.best_iteration)
gA.save_model(str(OUT / "lgbm_arrivals.txt"))
mae_a = np.abs(predA_all[is_test] - yA[is_test]).mean()
mae_a_base = np.abs(feat.arr_4w.values[is_test] - yA[is_test]).mean()
print(f"arrivals model: {gA.best_iteration} iters in {time.time() - t0:.0f}s; test MAE {mae_a:.3f} vs 4wk baseline {mae_a_base:.3f}", flush=True)

# ---------- departures predictions from the v2 run (same ordering as is_test) ----------
dp = pd.read_parquet(OUT / "v2_test_predictions.parquet")
assert (dp.station.values == S_idx[is_test]).all() and (dp.hour.values == t_hours[is_test].values).all()

tst = pd.DataFrame({"station": S_idx[is_test], "hour": t_hours[is_test], "yD": y[is_test], "yA": yA[is_test]})
tst["date"] = tst.hour.dt.normalize()
tst["h"] = tst.hour.dt.hour
models = {
    "naive_4wk": (feat.same_hour_4w.values[is_test], feat.arr_4w.values[is_test]),
    "naive_lastweek": (feat.lag_168.values[is_test], feat.arr_lag_168.values[is_test]),
    "lightgbm": (dp.lightgbm_v2.values, predA_all[is_test]),
}
for name, (pd_, pa_) in models.items():
    tst[f"net_{name}"] = pa_ - pd_
tst["net_true"] = tst.yA - tst.yD

WINDOWS = {"AM rush 06-10": [6, 7, 8, 9], "PM rush 16-20": [16, 17, 18, 19]}
Ks = [10, 20, 40]
dates = np.sort(tst.date.unique())
n_days = len(dates)
rng = np.random.default_rng(0)
B = 2000
bidx = rng.integers(0, n_days, size=(B, n_days))
rows, extra = [], {}


def rank_corr(a, b):
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return np.corrcoef(ra, rb)[0, 1]


for wname, hrs in WINDOWS.items():
    g = tst[tst.h.isin(hrs)].groupby(["date", "station"])[["net_true"] + [f"net_{m}" for m in models]].sum()
    mats = {c: g[c].unstack("station").reindex(dates).values for c in g.columns}  # (days, stations)
    truth = mats["net_true"]
    print(f"\n##### {wname}: {n_days} days x {truth.shape[1]} stations; "
          f"mean |net|={np.abs(truth).mean():.2f}, share of station-days with net<=-8: {(truth <= -8).mean():.1%}, "
          f"net>=8: {(truth >= 8).mean():.1%}", flush=True)
    per_day = {}
    for m in models:
        pr = mats[f"net_{m}"]
        r = {"window": wname, "model": m, "net_MAE": np.abs(pr - truth).mean(),
             "spearman": np.mean([rank_corr(pr[d], truth[d]) for d in range(n_days)])}
        for side, sgn in [("drain", 1), ("fill", -1)]:  # drain: most negative net first
            sc, tr = sgn * -pr, sgn * -truth  # larger = more drain (or fill)
            for K in Ks:
                prec, capt = np.zeros(n_days), np.zeros(n_days)
                for d in range(n_days):
                    top_p = np.argsort(-sc[d])[:K]
                    top_t = np.argsort(-tr[d])[:K]
                    prec[d] = len(set(top_p) & set(top_t)) / K
                    best = np.maximum(tr[d][top_t], 0).sum()
                    capt[d] = np.maximum(tr[d][top_p], 0).sum() / best if best > 0 else np.nan
                r[f"{side}_P@{K}"] = prec.mean()
                r[f"{side}_capture@{K}"] = np.nanmean(capt)
                per_day[(m, side, K, "prec")] = prec
        # AUC for severe drains/fills
        for side, thr, sgn in [("drain", -8, 1), ("fill", 8, -1)]:
            lab = (truth <= thr) if side == "drain" else (truth >= thr)
            if 0 < lab.sum() < lab.size:
                r[f"{side}_AUC(|net|>=8)"] = roc_auc_score(lab.ravel(), (sgn * -pr).ravel())
        rows.append(r)
    # bootstrap CI: LightGBM minus best naive on P@20 (both sides)
    for side in ["drain", "fill"]:
        for K in [20]:
            a = per_day[("lightgbm", side, K, "prec")]
            for b_name in ["naive_4wk", "naive_lastweek"]:
                b = per_day[(b_name, side, K, "prec")]
                diff = a[bidx].mean(1) - b[bidx].mean(1)
                extra[(wname, side, K, b_name)] = (a.mean() - b.mean(), *np.percentile(diff, [2.5, 97.5]))

res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
cols = ["window", "model", "net_MAE", "spearman", "drain_P@10", "drain_P@20", "drain_P@40", "drain_capture@20",
        "drain_AUC(|net|>=8)", "fill_P@20", "fill_capture@20", "fill_AUC(|net|>=8)"]
print("\n=== REBALANCING METRICS (test: Jan-Feb 2025; random P@20 = 0.05) ===")
print(res[cols].round(3).to_string(index=False))
print("\n=== P@20 improvement of LightGBM, bootstrap over days (95% CI) ===")
for (w_, side, K, b), (pt, lo, hi) in extra.items():
    print(f"{w_} {side:5s} P@{K} vs {b:14s}: {pt:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
res.to_csv(OUT / "rebalance_metrics.csv", index=False)

# ---------- sample daily plan ----------
names = pd.read_parquet(PROC / "stations.parquet").set_index("station_id").station_name
sample_day = TEST_START + pd.Timedelta(days=42)  # 2025-02-12 (a Wednesday) with the default window
plan = []
for wname, hrs in WINDOWS.items():
    g = tst[(tst.date == sample_day) & tst.h.isin(hrs)].groupby("station")[["net_true", "net_lightgbm", "net_naive_4wk"]].sum()
    g["station_name"] = [names.loc[ids[s]] for s in g.index]
    for action, asc in [("RESTOCK (predicted to drain)", True), ("REMOVE BIKES (predicted to fill)", False)]:
        top = g.sort_values("net_lightgbm", ascending=asc).head(8).copy()
        top.insert(0, "action", action)
        top.insert(0, "window", wname)
        plan.append(top.reset_index())
plan = pd.concat(plan)
plan.round(1).to_csv(OUT / "rebalance_sample_plan_2025-02-12.csv", index=False)
print("\n=== SAMPLE PLAN 2025-02-12 (net = arrivals - departures over window) ===")
print(plan.round(1)[["window", "action", "station_name", "net_lightgbm", "net_true"]].to_string(index=False))
print("done", flush=True)

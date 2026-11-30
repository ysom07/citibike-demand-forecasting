"""Direct net-flow model: one sample per station x day x rush window, target = arrivals - departures.

Compared with the earlier approach (forecast arrivals and departures separately, then subtract).
Same split, same top-K metrics.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from common import *  # noqa
from sklearn.metrics import roc_auc_score

from windows import *  # noqa: E402,F401  (window dataset: W, FEATS, WIN, dates_all, ...)
tr, va, te = (W.split == s for s in ("train", "val", "test"))

# ---------- direct model: choose objective/features on val ----------
def fit_direct(tag, feats, objective, **kw):
    t = time.time()
    params = dict(objective=objective, learning_rate=0.03, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=8, verbose=-1, seed=0, **kw)
    dtr = lgb.Dataset(W.loc[tr, feats], W.y_net[tr], categorical_feature=["station"] if "station" in feats else "auto")
    dva = lgb.Dataset(W.loc[va, feats], W.y_net[va], reference=dtr)
    g_ = lgb.train(params, dtr, num_boost_round=4000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    pv = g_.predict(W.loc[va, feats], num_iteration=g_.best_iteration)
    mae = np.abs(pv - W.y_net[va]).mean()
    print(f"{tag:34s} iters={g_.best_iteration:4d} val net MAE={mae:.4f} ({time.time() - t:.0f}s)", flush=True)
    return g_, mae


print("--- direct model variants (val) ---", flush=True)
no_station = [c for c in FEATS if c != "station"]
cands = {
    "l2, with station id": (FEATS, "regression", {}),
    "l2, no station id": (no_station, "regression", {}),
    "huber(10), no station id": (no_station, "huber", {"alpha": 10.0}),
    "l1, no station id": (no_station, "regression_l1", {}),
}
# the variant was chosen on data before Sep 2024 (src/tune_config.py), not on the Nov-Dec validation days
_key = {"l2_station": "l2, with station id", "l2": "l2, no station id", "huber": "huber(10), no station id", "l1": "l1, no station id"}
assert TUNED is not None, "run `python src/tune_config.py` first"
cands = {_key[TUNED["window"]["variant"]]: cands[_key[TUNED["window"]["variant"]]]}
fits = {k: (fit_direct(k, f, o, **kw), f) for k, (f, o, kw) in cands.items()}
best_k = next(iter(fits))
(gD, _), feats_D = fits[best_k]
print(f"best on val: {best_k}", flush=True)
gD.save_model(str(OUT / "lgbm_netflow_direct.txt"))
W["pred_direct"] = np.nan
W.loc[:, "pred_direct"] = gD.predict(W[feats_D], num_iteration=gD.best_iteration)

# ---------- arrivals-minus-departures hourly forecast (existing models) ----------
t0 = time.time()
NOPROF = [c for c in ALL_COLS if c not in ("prof_how", "prof_ratio")]
gDep = lgb.Booster(model_file=str(OUT / "lgbm_v2_seed0.txt"))
gArr = lgb.Booster(model_file=str(OUT / "lgbm_arrivals.txt"))
DEP_COLS = gDep.feature_name()  # the tuned departures model may use a different feature set than the arrivals model
net_pred = gArr.predict(feat[NOPROF]) - gDep.predict(feat[DEP_COLS])
dp = pd.read_parquet(OUT / "v2_test_predictions.parquet")  # 3-seed departures on test
assert (dp.station.values == S_idx[is_test]).all()
net_pred[is_test] = gArr.predict(feat.loc[is_test, NOPROF]) - dp.lightgbm_v2.values
NH = np.full((N_ST, T), np.nan, np.float32)
NH[S_idx, T_idx] = net_pred
NHd = NH.reshape(N_ST, NDAY, 24)
print(f"hourly A-D forecasts ready ({time.time() - t0:.0f}s)", flush=True)
W["pred_AminusD"] = np.nan
for wi, hrs in enumerate(WIN.values()):
    m = (W.win == wi)
    W.loc[m, "pred_AminusD"] = NHd[:, :, hrs].sum(2)[W.station[m].values, W.di[m].values]
W["pred_naive4w"] = W.nw_4w
W["pred_naive_lastweek"] = W.nw_l7

# ---------- blend weight chosen on val per window ----------
W["pred_blend"] = np.nan
BLEND_W = {}
for wi, wname in enumerate(WIN):
    mv, ma = va & (W.win == wi), (W.win == wi)
    best_w, best_v = 0.0, 1e9
    for wt in np.linspace(0, 1, 11):
        v = np.abs(wt * W.pred_direct[mv] + (1 - wt) * W.pred_AminusD[mv] - W.y_net[mv]).mean()
        if v < best_v:
            best_w, best_v = wt, v
    W.loc[ma, "pred_blend"] = best_w * W.pred_direct[ma] + (1 - best_w) * W.pred_AminusD[ma]
    print(f"{wname}: blend weight on direct model = {best_w:.1f} (val net MAE {best_v:.3f})", flush=True)
    BLEND_W[wname] = float(best_w)
import json  # noqa: E402
(OUT / "blend_weights.json").write_text(json.dumps(BLEND_W, indent=2))  # read by eval_forecast_weather.py

# ---------- evaluation (test) ----------
MODELS = {"naive_4wk": "pred_naive4w", "naive_lastweek": "pred_naive_lastweek", "AminusD (prev)": "pred_AminusD",
          "direct_net": "pred_direct", "blend": "pred_blend"}
Ks = [10, 20, 40]
test_days = np.where(d_test)[0]
nd = len(test_days)
rng = np.random.default_rng(0)
bidx = rng.integers(0, nd, size=(2000, nd))


def to_mat(wi, col):
    m = te & (W.win == wi)
    M = np.full((nd, N_ST), np.nan)
    M[W.di[m].values - test_days[0], W.station[m].values] = W.loc[m, col].values
    return M


def rank_corr(a, b):
    return np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]


rows, per_day = [], {}
for wi, wname in enumerate(WIN):
    truth = to_mat(wi, "y_net")
    for mname, col in MODELS.items():
        pr = to_mat(wi, col)
        assert not np.isnan(pr).any(), (mname, wname)
        r = {"window": wname, "model": mname, "net_MAE": np.abs(pr - truth).mean(),
             "spearman": np.mean([rank_corr(pr[d], truth[d]) for d in range(nd)])}
        for side, sgn in [("drain", 1), ("fill", -1)]:
            sc, trr = sgn * -pr, sgn * -truth
            for K in Ks:
                prec, capt = np.zeros(nd), np.zeros(nd)
                for d in range(nd):
                    tp, tt = np.argsort(-sc[d])[:K], np.argsort(-trr[d])[:K]
                    prec[d] = len(set(tp) & set(tt)) / K
                    best = np.maximum(trr[d][tt], 0).sum()
                    capt[d] = np.maximum(trr[d][tp], 0).sum() / best if best > 0 else np.nan
                r[f"{side}_P@{K}"], r[f"{side}_capture@{K}"] = prec.mean(), np.nanmean(capt)
                per_day[(wname, mname, side, K)] = prec
        for side, thr, sgn in [("drain", -8, 1), ("fill", 8, -1)]:
            lab = (truth <= thr) if side == "drain" else (truth >= thr)
            r[f"{side}_AUC"] = roc_auc_score(lab.ravel(), (sgn * -pr).ravel())
        rows.append(r)
res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
cols = ["window", "model", "net_MAE", "spearman", "drain_P@10", "drain_P@20", "drain_P@40", "drain_capture@20",
        "drain_AUC", "fill_P@20", "fill_capture@20", "fill_AUC"]
print("\n=== TEST: direct net-flow vs earlier approach (random P@20 = 0.05) ===")
print(res[cols].round(3).to_string(index=False))

print("\n=== P@20 difference, bootstrap over days (95% CI) ===")
for wname in WIN:
    for side in ["drain", "fill"]:
        for a_, b_ in [("direct_net", "naive_4wk"), ("blend", "naive_4wk"), ("blend", "AminusD (prev)")]:
            a, b = per_day[(wname, a_, side, 20)], per_day[(wname, b_, side, 20)]
            d_ = a[bidx].mean(1) - b[bidx].mean(1)
            lo, hi = np.percentile(d_, [2.5, 97.5])
            flag = "*" if lo > 0 else ""
            print(f"{wname} {side:5s} {a_:10s} vs {b_:15s}: {a.mean() - b.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {flag}")
res.to_csv(OUT / "rebalance2_metrics.csv", index=False)

# ---------- export serving artifacts (used by the API) ----------
SERVE = OUT / "serving"
SERVE.mkdir(exist_ok=True)
meta = pd.DataFrame({"station_idx": np.arange(N_ST), "station_id": ids,
                     "station_name": st.station_name.values, "lat": lat, "lng": lng})
meta.to_parquet(SERVE / "stations.parquet", index=False, compression="zstd")
hr = pd.DataFrame({
    "station_idx": S_idx[is_test], "hour": t_hours[is_test], "dep_actual": y[is_test],
    "arr_actual": A[S_idx[is_test], T_idx[is_test]], "dep_pred": dp.lightgbm_v2.values,
    "dep_pred_blend": dp.blend.values, "dep_base": feat.same_hour_4w.values[is_test],
    "arr_pred": gArr.predict(feat.loc[is_test, NOPROF]), "arr_base": feat.arr_4w.values[is_test]})
hr = hr.astype({c: "float32" for c in hr.select_dtypes("float64").columns})
hr.to_parquet(SERVE / "hourly_test.parquet", index=False, compression="zstd")
wt = W.loc[te, ["station", "di", "win", "y_net", "y_dep", "y_arr", "pred_naive4w", "pred_AminusD", "pred_direct", "pred_blend"]].copy()
wt["date"] = dates_all[wt.di.values]
wt["window"] = np.where(wt.win == 0, "AM", "PM")
wt = wt.rename(columns={"station": "station_idx"}).drop(columns=["di", "win"])
wt.to_parquet(SERVE / "windows_test.parquet", index=False, compression="zstd")
print(f"serving artifacts saved: {len(hr):,} hourly rows, {len(wt):,} window rows", flush=True)
print("done", flush=True)

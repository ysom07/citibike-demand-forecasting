"""v2 experiments: new features, baseline-offset LightGBM, tuning on val, seeds, CNN blend, bootstrap CIs."""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from common import *  # noqa

torch.set_num_threads(8)
BASE = feat.same_hour_4w.values + 0.25
INIT = np.log(BASE)
LAGS_BASELINE = feat.same_hour_4w.values

res = []


def fit(tag, cols, offset, leaves=127, min_data=200, lr=0.08, seed=0, rounds=2000, ff=0.8, l2=5.0):
    t = time.time()
    params = dict(objective="poisson", learning_rate=lr, num_leaves=leaves, min_data_in_leaf=min_data,
                  feature_fraction=ff, bagging_fraction=0.7, bagging_freq=1, lambda_l2=l2,
                  num_threads=8, verbose=-1, seed=seed)
    dtr = lgb.Dataset(feat.loc[is_train, cols], y[is_train], init_score=INIT[is_train] if offset else None,
                      categorical_feature=["station"])
    dva = lgb.Dataset(feat.loc[is_val, cols], y[is_val], init_score=INIT[is_val] if offset else None, reference=dtr)
    g = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    if offset:
        pred = np.exp(g.predict(feat[cols], num_iteration=g.best_iteration, raw_score=True) + INIT)
    else:
        pred = g.predict(feat[cols], num_iteration=g.best_iteration)
    mv = metrics(tag, pred, is_val)
    print(f"{tag:38s} iters={g.best_iteration:4d} val MAE={mv['MAE']:.4f} dev={mv['poisson_dev']:.4f} ({time.time() - t:.0f}s)", flush=True)
    res.append({"tag": tag, **{k: mv[k] for k in ["MAE", "poisson_dev"]}})
    return g, pred


# ---- stage 1: features and offset ----
print("--- stage 1: features / offset (val) ---", flush=True)
NOPROF = [c for c in ALL_COLS if c not in ("prof_how", "prof_ratio")]  # these use train targets in-sample
# The 12-month study compared 5 variants (see results/archive_12month): station-profile features and the baseline
# offset both hurt. The 24-month rerun keeps the two that matter to save compute.
CONFIGS = {
    "v1 feats, no offset": (BASE_COLS, False),
    "v2 feats minus profile, no offset": (NOPROF, False),
}
runs = {k: fit(k, c, o) for k, (c, o) in CONFIGS.items()}

best_tag = min(runs, key=lambda k: metrics(k, runs[k][1], is_val)["poisson_dev"])
use_cols, use_off = CONFIGS[best_tag]
print(f"best stage-1 on val: {best_tag}", flush=True)

# ---- stage 2: small hyperparameter search ----
print("--- stage 2: tuning (val) ---", flush=True)
# Reduced grid: the two best settings from the 12-month search (the full 4-point grid is in the archived log)
grid = [dict(leaves=255, min_data=100, lr=0.05), dict(leaves=127, min_data=400, lr=0.05, ff=0.6)]
cand = {"default": runs[best_tag]}
for i, kw in enumerate(grid):
    cand[f"tune{i}:{kw}"] = fit(f"tune{i} {kw}", use_cols, use_off, **kw)
best_cfg = min(cand, key=lambda k: metrics(k, cand[k][1], is_val)["poisson_dev"])
print(f"best config on val: {best_cfg}", flush=True)
kw_best = {} if best_cfg == "default" else grid[int(best_cfg.split(":")[0][4:])]

# ---- stage 3: seed average ----
print("--- stage 3: 3-seed average ---", flush=True)
seed_preds = []
gbms = []
for sd in [0, 1, 2]:
    g, pr = fit(f"final seed{sd}", use_cols, use_off, seed=sd, **kw_best)
    seed_preds.append(pr)
    gbms.append(g)
lgbm2 = np.mean(seed_preds, axis=0)
gbms[0].save_model(str(OUT / "lgbm_v2_seed0.txt"))

# ---- CNN preds (saved weights) and blend ----
net = Net()
net.load_state_dict(torch.load(OUT / "cnn.pt"))
cnn = np.zeros(len(y), np.float32)
m = is_val | is_test
cnn[m] = cnn_predict(net, S_idx[m], T_idx[m])

best_w, best_v = 0, 1e9
for wgt in np.linspace(0, 1, 11):
    v = metrics("b", wgt * cnn + (1 - wgt) * lgbm2, is_val)["MAE"]
    if v < best_v:
        best_w, best_v = wgt, v
blend = best_w * cnn + (1 - best_w) * lgbm2
print(f"blend weight on CNN (picked on val): {best_w:.1f}", flush=True)

preds = {"naive_4wk_same_hour": LAGS_BASELINE, "naive_lag168": feat.lag_168.values,
         "lightgbm_v1": runs["v1 feats, no offset"][1], "lightgbm_v2": lgbm2, "temporal_cnn": cnn, "blend": blend}

rows = []
for split, mask in [("val", is_val), ("test", is_test)]:
    for k, v in preds.items():
        rows.append({**metrics(k, v, mask), "split": split})
out = pd.DataFrame(rows)
print("\n=== OVERALL (v2) ===")
print(out.round(4).to_string(index=False))

# ---- bootstrap CIs over test days ----
day = np.asarray(t_hours[is_test].normalize())
udays, dinv = np.unique(day, return_inverse=True)
yt = y[is_test]
abs_err = {k: np.abs(v[is_test] - yt) for k, v in preds.items()}
sum_err = {k: np.bincount(dinv, weights=e) for k, e in abs_err.items()}
cnt = np.bincount(dinv).astype(float)
rng = np.random.default_rng(0)
B = 2000
idx = rng.integers(0, len(udays), size=(B, len(udays)))
base = sum_err["naive_4wk_same_hour"]
print("\n=== TEST MAE improvement vs strongest naive baseline (bootstrap over days, 95% CI) ===")
ci_rows = []
for k in ["lightgbm_v1", "lightgbm_v2", "temporal_cnn", "blend"]:
    imp = 1 - (sum_err[k][idx].sum(1) / cnt[idx].sum(1)) / (base[idx].sum(1) / cnt[idx].sum(1))
    lo, hi = np.percentile(imp, [2.5, 97.5])
    pt = 1 - sum_err[k].sum() / base.sum()
    print(f"{k:14s} {pt * 100:5.1f}%  [{lo * 100:.1f}%, {hi * 100:.1f}%]")
    ci_rows.append({"model": k, "improvement": pt, "ci_lo": lo, "ci_hi": hi})
pd.DataFrame(ci_rows).to_csv(OUT / "v2_bootstrap.csv", index=False)
# blend vs v1 LightGBM
imp = 1 - (sum_err["blend"][idx].sum(1)) / (sum_err["lightgbm_v1"][idx].sum(1))
print(f"blend vs lightgbm_v1: {(1 - sum_err['blend'].sum() / sum_err['lightgbm_v1'].sum()) * 100:.1f}% "
      f"[{np.percentile(imp, 2.5) * 100:.1f}%, {np.percentile(imp, 97.5) * 100:.1f}%]")

seg = {"weekday": dow[T_idx] < 5, "weekend": dow[T_idx] >= 5, "rain (>=0.5mm)": prec[T_idx] >= 0.5,
       "snow (>0)": snow[T_idx] > 0, "rush 7-9 & 17-19": np.isin(hod[T_idx], [7, 8, 9, 17, 18, 19]),
       "cold (<0C)": temp[T_idx] < 0}
segrows = [{"segment": s, "n": int((is_test & sm).sum()), **metrics(k, preds[k], is_test & sm)}
           for s, sm in seg.items() for k in ["naive_4wk_same_hour", "lightgbm_v1", "lightgbm_v2", "temporal_cnn", "blend"]]
segdf = pd.DataFrame(segrows)
print("\n=== TEST MAE BY SEGMENT ===")
print(segdf.pivot(index="segment", columns="model", values="MAE").round(3).to_string())

imp_g = pd.Series(gbms[0].feature_importance("gain"), index=use_cols).sort_values(ascending=False)
print("\ntop features v2 (gain share):\n", (imp_g / imp_g.sum()).head(12).round(3).to_string())

out.to_csv(OUT / "v2_overall.csv", index=False)
segdf.to_csv(OUT / "v2_segments.csv", index=False)
pd.DataFrame({"station": S_idx[is_test], "hour": t_hours[is_test], "y": y[is_test],
              **{k: v[is_test] for k, v in preds.items()}}).to_parquet(OUT / "v2_test_predictions.parquet")
print("done", flush=True)

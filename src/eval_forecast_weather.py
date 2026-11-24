"""Re-evaluate the trained models with day-ahead FORECAST weather instead of observed weather (fixed test set).

Models are unchanged (trained on observed weather). Only the weather inputs of the test rows are swapped for the forecast
that Open-Meteo issued one day earlier, which is what a deployed system would have. Reports hourly departures and
rush-hour rebalancing, observed-weather vs forecast-weather, against the 4-week baseline.
"""
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from windows import *  # noqa  (brings in common)

assert feat_fc is not None and WFC is not None, "run: python src/fetch_weather.py <start> <end> forecast"
NOPROF = [c for c in ALL_COLS if c not in ("prof_how", "prof_ratio")]
rng = np.random.default_rng(0)
rows = []

# ---------------- hourly departures ----------------
gDep = lgb.Booster(model_file=str(OUT / "lgbm_v2_seed0.txt"))
DEP_COLS = gDep.feature_name()  # the tuned departures model may use fewer features than the arrivals model
X_obs = feat.loc[is_test, NOPROF]  # superset (also feeds the arrivals model)
X_fc = X_obs.copy()
X_fc[WEATHER_COLS] = feat_fc.loc[is_test, WEATHER_COLS].values
assert not X_fc[WEATHER_COLS].isna().any().any(), "forecast weather missing in test period"
p_obs, p_fc = gDep.predict(X_obs[DEP_COLS]), gDep.predict(X_fc[DEP_COLS])
yt, base = y[is_test], feat.same_hour_4w.values[is_test]
days, inv = np.unique(np.asarray(t_hours[is_test].normalize()), return_inverse=True)
cnt = np.bincount(inv).astype(float)
S = {k: np.bincount(inv, weights=np.abs(v - yt)) for k, v in {"base": base, "obs": p_obs, "fc": p_fc}.items()}
idx = rng.integers(0, len(days), size=(2000, len(days)))
print("=== HOURLY DEPARTURES, fixed test (59 days), tuned LightGBM seed 0 ===")
for k, name in [("obs", "observed weather"), ("fc", "day-ahead FORECAST weather")]:
    gain = 1 - S[k].sum() / S["base"].sum()
    b = 1 - (S[k][idx].sum(1)) / (S["base"][idx].sum(1))
    print(f"{name:28s} MAE {S[k].sum() / cnt.sum():.4f}  gain vs 4-week baseline {100 * gain:.1f}% "
          f"[{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]")
    rows.append({"task": "hourly", "weather": k, "MAE": S[k].sum() / cnt.sum(), "gain": gain,
                 "ci_lo": np.percentile(b, 2.5), "ci_hi": np.percentile(b, 97.5)})
print(f"(baseline MAE {S['base'].sum() / cnt.sum():.4f})")

# ---------------- rebalancing ----------------
gArr = lgb.Booster(model_file=str(OUT / "lgbm_arrivals.txt"))
gNet = lgb.Booster(model_file=str(OUT / "lgbm_netflow_direct.txt"))
FEATS_D = gNet.feature_name()  # whichever variant tune_config.py chose
log = open(OUT / "logs" / "36m_4_rebalance2.log").read()
w_direct = [float(x) for x in re.findall(r"blend weight on direct model = ([0-9.]+)", log)]  # AM, PM (picked on validation)
print(f"\nblend weights on the direct model (from the validation-based run): {w_direct}")

te_rows = np.asarray(W.split == "test")
Wt_obs = W.loc[te_rows, FEATS_D]
Wt_fc = Wt_obs.copy()
Wt_fc[WINDOW_WEATHER_COLS] = WFC.loc[te_rows, WINDOW_WEATHER_COLS].values
assert not Wt_fc[WINDOW_WEATHER_COLS].isna().any().any()
direct = {"obs": gNet.predict(Wt_obs), "fc": gNet.predict(Wt_fc)}

hourly_net = {}
for k, X in [("obs", X_obs), ("fc", X_fc)]:
    nh = np.full((N_ST, T), np.nan, np.float32)
    nh[S_idx[is_test], T_idx[is_test]] = gArr.predict(X) - (p_obs if k == "obs" else p_fc)
    hourly_net[k] = nh.reshape(N_ST, NDAY, 24)

Wte = W.loc[te_rows].reset_index(drop=True)
test_days = np.where(d_test)[0]
nd = len(test_days)
bidx = rng.integers(0, nd, size=(2000, nd))
K = 20


def mat(vals, wi):
    m = (Wte.win == wi).values
    M = np.full((nd, N_ST), np.nan)
    M[Wte.di[m].values - test_days[0], Wte.station[m].values] = np.asarray(vals)[m]
    return M


def prec(pr, truth, side):
    sgn = 1 if side == "drain" else -1  # drain = most NEGATIVE net flow first (ascending); fill = most positive first
    return np.array([len(set(np.argsort(sgn * pr[d])[:K]) & set(np.argsort(sgn * truth[d])[:K])) / K for d in range(nd)])


print("\n=== REBALANCING, fixed test (top-20 precision; random = 0.05) ===")
pool = {}
for wi, wname in enumerate(WIN):
    hrs = list(WIN.values())[wi]
    truth = mat(Wte.y_net, wi)
    base_net = mat(Wte.nw_4w, wi)
    base_stats = {s: prec(base_net, truth, s) for s in ("drain", "fill")}
    print(f"\n{wname}:  baseline net-MAE {np.abs(base_net - truth).mean():.3f}  drain P@20 {base_stats['drain'].mean():.3f}  fill P@20 {base_stats['fill'].mean():.3f}")
    for k, name in [("obs", "observed weather"), ("fc", "FORECAST weather")]:
        amd = hourly_net[k][:, :, hrs].sum(2)[Wte.station.values, Wte.di.values]
        blend = w_direct[wi] * direct[k] + (1 - w_direct[wi]) * amd
        for mname, vals in [("direct", direct[k]), ("blend", blend)]:
            pr = mat(vals, wi)
            line = {"task": f"rebalance {wname}", "weather": k, "model": mname, "net_MAE": np.abs(pr - truth).mean()}
            out = f"  {name:17s} {mname:6s} net-MAE {line['net_MAE']:.3f}"
            for s in ("drain", "fill"):
                p = prec(pr, truth, s)
                d = p[bidx].mean(1) - base_stats[s][bidx].mean(1)
                line[f"{s}_P@20"], line[f"{s}_diff"] = p.mean(), p.mean() - base_stats[s].mean()
                line[f"{s}_ci_lo"], line[f"{s}_ci_hi"] = np.percentile(d, 2.5), np.percentile(d, 97.5)
                out += f" | {s} P@20 {p.mean():.3f} ({line[f'{s}_diff']:+.3f} [{line[f'{s}_ci_lo']:+.3f}, {line[f'{s}_ci_hi']:+.3f}])"
            rows.append(line)
            print(out)
pd.DataFrame(rows).to_csv(OUT / "forecast_weather_eval.csv", index=False)
print("\ndone", flush=True)

"""Window-level net-flow dataset: one row per station x day x rush window (AM 06-10, PM 16-20).

Target `y_net` = arrivals - departures over the window. Features use only information from previous days
(same window on days -1, -2, -3, -7, -14, -21, -28, 4-week averages, trends) plus weather and calendar for that window.
Shared by rebalance2.py and rolling_backtest.py.
"""
import numpy as np
import pandas as pd
from common import *  # noqa

WIN = {"AM rush 06-10": [6, 7, 8, 9], "PM rush 16-20": [16, 17, 18, 19]}
NDAY = T // 24
assert NDAY * 24 == T
dates_all = pd.date_range(T0, periods=NDAY, freq="D")
Dd, Aa = D.reshape(N_ST, NDAY, 24), A.reshape(N_ST, NDAY, 24)
DAYS = np.arange(28, NDAY)
d_train = np.asarray(dates_all < VAL_START)
d_val = np.asarray((dates_all >= VAL_START) & (dates_all < TEST_START))
d_test = np.asarray(dates_all >= TEST_START)
tmp, prc, sno, wnd, hmd = (x.reshape(NDAY, 24) for x in (temp, prec, snow, wind, hum))
tday = tmp.mean(1)
hol_day = np.isin(dates_all, hol).astype(np.float32)
FCW = tuple(x.reshape(NDAY, 24) for x in fc_raw) if fc_raw is not None else None  # forecast weather, same shape as tmp...
frames_fc = []

# ---------- window-level features ----------
frames = []
for wi, (wname, hrs) in enumerate(WIN.items()):
    DW, AW = Dd[:, :, hrs].sum(2), Aa[:, :, hrs].sum(2)
    NW = AW - DW
    g = lambda M, k: M[:, DAYS - k]  # noqa: E731
    f = {}
    for k in (1, 2, 3, 7, 14, 21, 28):
        f[f"nw_l{k}"] = g(NW, k)
    for k in (1, 7):
        f[f"dw_l{k}"], f[f"aw_l{k}"] = g(DW, k), g(AW, k)
    four = [g(NW, k) for k in (7, 14, 21, 28)]
    f["nw_4w"] = np.mean(four, 0)
    f["nw_4w_min"], f["nw_4w_max"] = np.min(four, 0), np.max(four, 0)
    f["dw_4w"] = np.mean([g(DW, k) for k in (7, 14, 21, 28)], 0)
    f["aw_4w"] = np.mean([g(AW, k) for k in (7, 14, 21, 28)], 0)
    f["nw_wk"] = np.mean([g(NW, k) for k in range(1, 8)], 0)
    f["dw_wk"] = np.mean([g(DW, k) for k in range(1, 8)], 0)
    f["dw_trend"] = f["dw_wk"] / (np.mean([g(DW, k) for k in range(8, 29)], 0) + 0.5)
    f = {k: v.ravel() for k, v in f.items()}
    n = len(DAYS)
    f["station"] = np.repeat(np.arange(N_ST), n).astype(np.int32)
    f["lat"], f["lng"] = np.repeat(lat, n), np.repeat(lng, n)
    di = np.tile(DAYS, N_ST)
    f["di"] = di
    f["win"] = np.full(len(di), wi)
    f["dow"] = dates_all.dayofweek.values[di]
    f["is_holiday"] = hol_day[di]
    f["w_temp"] = tmp[:, hrs].mean(1)[di]
    f["w_precip"] = prc[:, hrs].sum(1)[di]
    f["w_snow"] = sno[:, hrs].sum(1)[di]
    f["w_wind"] = wnd[:, hrs].mean(1)[di]
    f["w_hum"] = hmd[:, hrs].mean(1)[di]
    prev7 = np.array([tday[max(d - 7, 0):d].mean() for d in range(NDAY)])
    f["temp_anom"] = (tmp[:, hrs].mean(1) - prev7)[di]
    f["precip_prevday"] = np.concatenate([[0], prc.sum(1)[:-1]])[di]
    if FCW is not None:  # same weather columns computed from the day-ahead forecast (for evaluation with realistic inputs)
        ft, fp, fs, fw, fh = FCW
        fprev7 = np.array([ft.mean(1)[max(d - 7, 0):d].mean() for d in range(NDAY)])
        frames_fc.append(pd.DataFrame({
            "w_temp": ft[:, hrs].mean(1)[di], "w_precip": fp[:, hrs].sum(1)[di], "w_snow": fs[:, hrs].sum(1)[di],
            "w_wind": fw[:, hrs].mean(1)[di], "w_hum": fh[:, hrs].mean(1)[di],
            "temp_anom": (ft[:, hrs].mean(1) - fprev7)[di],
            "precip_prevday": np.concatenate([[np.nan], fp.sum(1)[:-1]])[di]}))
    f["y_net"] = NW[:, DAYS].ravel()
    f["y_dep"], f["y_arr"] = DW[:, DAYS].ravel(), AW[:, DAYS].ravel()
    frames.append(pd.DataFrame(f))
W = pd.concat(frames, ignore_index=True)
WFC = pd.concat(frames_fc, ignore_index=True) if frames_fc else None  # row-aligned with W
WINDOW_WEATHER_COLS = ["w_temp", "w_precip", "w_snow", "w_wind", "w_hum", "temp_anom", "precip_prevday"]
# Train on forecasts where available (see common.py): rows before the test period use the day-ahead forecast weather when the
# archive has it; `W_obs` keeps the observed values so "observed weather" evaluations stay untouched.
W_obs = W[WINDOW_WEATHER_COLS].copy()
if WFC is not None and TRAIN_ON_FC:
    _wuse = np.asarray(dates_all[W.di.values] < TEST_START) & WFC[WINDOW_WEATHER_COLS].notna().all(axis=1).values
    W.loc[_wuse, WINDOW_WEATHER_COLS] = WFC.loc[_wuse, WINDOW_WEATHER_COLS].values
W["split"] = np.where(d_train[W.di], "train", np.where(d_val[W.di], "val", np.where(d_test[W.di], "test", "none")))
print(f"window samples: {W.split.value_counts().to_dict()}", flush=True)

FEATS = [c for c in W.columns if c not in ("di", "y_net", "y_dep", "y_arr", "split")]

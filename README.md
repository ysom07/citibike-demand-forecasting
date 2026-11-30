# 🚲 Citi Bike demand forecasting & rebalancing

Day-ahead hourly demand forecasts for the 400 busiest Citi Bike stations in NYC, and a rush-hour **rebalancing planner** that says which stations will run out of bikes (restock) and which will fill up (clear docks).

Built on three years of public trip data (about 111 million trips, Mar 2022 – Feb 2025) plus hourly weather. Everything is evaluated on days **never used for training, tuning or choosing stations**, against a strong seasonal baseline, with bootstrap confidence intervals. The headline gain is re-checked with a rolling-origin backtest over six different months, and again with **real day-ahead weather forecasts** instead of observed weather.

![Rebalancing map](docs/app_rebalancing_map.jpg)

## Problem statement

Bike-share systems fail in two ways: **empty stations** (riders can't take a bike) and **full stations** (riders can't return one). Operators fix this by sending trucks to move bikes, but trucks are limited, so they need to know *tomorrow morning, which stations will run out, and which will overflow?*

This project answers that in two steps:

1. **Forecast** hourly departures and arrivals for each of the 400 busiest stations, one day ahead.
2. **Rebalance**: turn the forecast into a ranked truck list for the morning (06–10) and evening (16–20) rush: the top-K stations to restock and the top-K to clear.

Success is measured against a strong baseline (the 4-week same-hour average), on days the models never saw, not against a naive guess.

### Results at a glance

| Question | Answer |
|---|---|
| Does the model beat a strong baseline on unseen days? | **Yes: 15% lower hourly error** (95% CI 12.7–18.2%), Jan–Feb 2025 |
| Does it hold with realistic weather inputs? | **Yes: 14.6%** using real day-ahead weather forecasts; 10.5% with no weather at all |
| Is it luck from one test window? | **No:** better than baseline in 6 of 6 rolling monthly folds (pooled 20–21%) |
| Does it help the rebalancing decision? | **Yes:** rush-hour net-flow error 14–20% lower; top-20 pick precision +3 to +5 points (all intervals above zero) |
| What is it not? | A backtest, not a live system; net flow is a proxy for shortages (see Limitations) |

## Architecture

```
 Citi Bike S3 trip files          Open-Meteo APIs
 (monthly zips, ~111M trips)      (observed + day-ahead forecast weather)
          │                                   │
          ▼                                   ▼
  src/build_dataset.py  (DuckDB)      src/fetch_weather.py
  trips → station × hour Parquet      hourly weather Parquet
          └───────────────┬───────────────────┘
                          ▼
         src/common.py / src/windows.py
         top-400 stations · lag, rolling, calendar, weather features
         time-based split: train → val → test (never shuffled)
                          │
          ┌───────────────┼──────────────────────┐
          ▼               ▼                      ▼
  Baselines         LightGBM (Poisson)     Temporal 1D-CNN (PyTorch)
  (4-wk avg,        tuned, 3 seeds         168h window, blended
  last week)              │                      │
                          └──────────┬───────────┘
                                     ▼
                  Hourly departures / arrivals forecast
                                     │
                                     ▼
           Rebalancing: direct net-flow model + (arrivals − departures)
           → ranked restock / remove lists per rush window
                                     │
        ┌────────────────────────────┼───────────────────────────┐
        ▼                            ▼                           ▼
 Evaluation                  results/serving/ (Parquet)     CI + manual retrain
 bootstrap CIs, rolling      committed backtest artifacts   (GitHub Actions)
 backtest, weather ablation          │
                                     ▼
                          FastAPI  (api/main.py)
                                     │
                                     ▼
                       Streamlit map app (app/streamlit_app.py)
                       Docker + docker-compose package both
```

**Design choices, in short**
- **DuckDB + Parquet** keep 111M trips to a few hundred MB; raw zips are deleted after aggregation.
- **LightGBM with a Poisson objective** because hourly counts are small non-negative integers; it is the main model.
- **Day-ahead features only:** every demand feature is at least 24 hours old, so nothing leaks from the forecast day.
- **Serving from committed artifacts** so anyone can run the API and app without downloading data or retraining.
- **One config file** (`src/pipeline_config.py`) defines the data window and splits, so the retrain workflow can roll the window forward.

## Results

Forecasts are **day-ahead**: they only use demand information available 24 hours before each hour, plus the weather for that hour. The tables below use observed weather; the sections "Realistic weather inputs" and the rolling backtest repeat the key results with real day-ahead weather forecasts, which cost under one point. The baseline is the strongest simple forecast I tried: the average of the same hour over the previous 4 weeks.

**Evaluation rules.** The 400 stations are chosen from trips before Sep 2024, features and hyperparameters were chosen on data before Aug 2024 (`src/tune_config.py`), and the Nov–Dec 2024 validation days are used only for early stopping and blend weights. No test day or rolling-fold day influenced any choice.

### 1. Hourly departures per station: fixed test set (2025-01-01 → 2025-02-28)

566,400 station-hours. Training covers Mar 2022 – Nov 2024 (two earlier winters); validation is 2024-11-16 → 2024-12-31.

| Model | MAE ↓ | WAPE ↓ | MAE gain vs 4-week baseline (95% CI) |
|---|---|---|---|
| Same hour last week | 2.379 | 0.603 | n/a (worse than baseline) |
| **4-week same-hour average (baseline)** | 1.919 | 0.486 | n/a |
| LightGBM, default settings | 1.628 | 0.413 | 15.1% (12.4 – 17.9) |
| **LightGBM tuned** (3 seeds) | **1.623** | **0.412** | **15.4% (12.7 – 18.2)** |
| Temporal CNN (168h window) | 1.676 | 0.425 | 12.6% (9.3 – 16.2) |
| LightGBM tuned + CNN blend | 1.621 | 0.411 | 15.5% (12.5 – 18.6) |

The tuned LightGBM is the main model. The CNN adds essentially nothing when blended (+0.1 point), so it is kept as an experiment, not a requirement. Confidence intervals come from resampling the 59 test days. Hourly counts at one station are small and noisy, so a ~40% WAPE is partly an irreducible floor.

### 2. Does the gain hold across months? Rolling-origin backtest

A single test window could be luck. So six months were each forecast by a model trained **only on earlier data** (train up to 14 days before the month, 14 days for early stopping):

| Test month | 4-week baseline MAE | LightGBM MAE (observed wx) | Gain, observed weather (95% CI) | **Gain, day-ahead forecast weather (95% CI)** |
|---|---|---|---|---|
| Sep 2024 | 3.541 | 2.974 | 16.0% (12.8 – 19.4) | 13.1% (10.2 – 16.3) |
| Oct 2024 | 3.035 | 2.750 | 9.4% (7.6 – 11.4) | 10.2% (8.6 – 12.0) |
| Nov 2024 | 3.616 | 2.408 | 33.4% (23.7 – 42.2) | 33.5% (24.1 – 42.3) |
| Dec 2024 | 2.780 | 1.867 | 32.9% (25.6 – 40.0) | 31.5% (24.5 – 38.4) |
| Jan 2025 | 1.925 | 1.616 | 16.1% (12.4 – 20.2) | 15.4% (11.1 – 19.9) |
| Feb 2025 | 1.911 | 1.694 | 11.4% (7.9 – 15.0) | 10.6% (7.2 – 14.2) |
| **Pooled, 181 test days** | | | **20.9% (18.0 – 24.1)** | **20.1% (17.0 – 23.2)** |

The model beats the baseline in **all six months**, with observed or forecast weather (forecast-weather range 10.2% – 33.5%). The biggest gains are in November and December, when demand falls quickly and a trailing 4-week average lags behind. In steadier months the gain is closer to 9–16%, so the fair headline is "10–16% in steady months, more during seasonal transitions". These folds use one LightGBM model (no CNN, no seed averaging), so they are slightly conservative compared with the table above.

![Rolling backtest](docs/app_rolling_backtest.jpg)

### 3. Rebalancing: forecasting net flow over the rush hours

Trip data cannot show how many bikes are docked, so the planner forecasts **net flow = arrivals − departures** over the morning (06–10) and evening (16–20) windows. Strongly negative means a station drains (needs bikes); strongly positive means it fills up. Each day, the K stations with the most extreme forecast are picked and compared with the K that truly had the biggest imbalance (P@20 = precision at 20; random picks score 0.05).

Fixed test set (Jan–Feb 2025):

| Window | Model | Net-flow MAE ↓ | Drain P@20 ↑ | Fill P@20 ↑ |
|---|---|---|---|---|
| Morning | 4-week average (baseline) | 6.01 | 0.559 | 0.588 |
| Morning | Direct net-flow model | 4.77 | 0.587 | 0.634 |
| Morning | **Blend** (direct + arrivals − departures) | **4.84** | **0.589** | **0.636** |
| Evening | 4-week average (baseline) | 6.52 | 0.520 | 0.430 |
| Evening | Direct net-flow model | 5.50 | 0.561 | 0.480 |
| Evening | **Blend** | **5.60** | **0.553** | **0.483** |

The blend beats the baseline on top-20 precision in all four cases by 3–5 points, with 95% intervals above zero (morning drain +3.0 [1.2, 4.7], morning fill +4.7 [3.1, 6.4], evening drain +3.3 [1.4, 5.3], evening fill +5.3 [3.1, 7.5]). Net-flow error is 14–20% lower. The direct model alone is slightly better on net-flow error; the blend is kept for ranking.

The same direct model, re-evaluated across the six rolling-origin months, beats the baseline on P@20 in all four cases too (+3.2 to +4.8 points with observed weather, +3.1 to +4.8 with forecast weather; all intervals above zero), with net-flow error 14–16% lower either way.

**Honest read:** the net-flow error improvement is clear, but ranking is a smaller effect, because the 4-week average already knows the usual commuter hubs. The value is in catching day-to-day deviations (weather, holidays, recent trends).

### Realistic weather inputs: how much of the gain depends on weather?

The main tables feed **observed** weather for the forecast hour, but a real day-ahead system only has a weather *forecast*. So the same trained LightGBM was re-evaluated with the forecast Open-Meteo issued **one day earlier** (Previous Runs API, `src/eval_forecast_weather.py`), and also retrained with no weather at all as a floor (`src/ablation_weather.py`). Weather is the mean of three points (Manhattan, Brooklyn, Queens). The model is trained on the day-ahead forecast wherever the archive has one (from Feb 2024) and on observed weather before that. Fixed test set, single-seed LightGBM:

| Weather input | Test MAE | Gain vs 4-week baseline (95% CI) |
|---|---|---|
| Observed weather (as in the tables above) | 1.625 | 15.3% (12.6 – 18.1) |
| **Day-ahead forecast weather (realistic)** | 1.639 | **14.6% (11.7 – 17.5)** |
| No weather at all (floor) | 1.717 | 10.5% (8.0 – 13.0) |

Weather is worth about 5% of the error (95% CI 2–9%), and real forecasts are good enough to keep nearly all of it: **about 15% is the realistic estimate**, with 10–11% as the weather-free floor. The forecasts are not flattering: over the test period their temperature error averages 1.2 °C, wind 3.6 km/h, and precipitation correlates 0.66 with what actually fell.

The rebalancing results survive the same swap: with forecast weather the blend still beats the baseline on top-20 precision by +3.1, +5.0, +3.1 and +5.3 points (morning drain/fill, evening drain/fill; all intervals above zero), and net-flow error is unchanged (morning 4.83, evening 5.61 vs 4.84 and 5.59 with observed weather).

### What changed between versions

| Version | Data | Evaluation | Hourly gain (fixed test) |
|---|---|---|---|
| First | 12 months (Mar 2024 – Feb 2025) | Stations and tuning chosen with test/validation overlap | 11.9% |
| Second | 24 months | Same overlap | 17.3% |
| **This one** | **36 months** | **Stations chosen before Sep 2024; tuning before Aug 2024; trained on forecast weather where available** | **15.4%** |

Adding the first extra year was the big step (11.9% → 17.3%, because the model finally saw a winter). Adding a second year and cleaning the evaluation cost about 2 points: the cleaner setup removes the flattering effects of choosing stations and settings with the test period in view, and the extra winter did not recover them. I kept the stricter numbers. Earlier results are in `results/archive_12month/` and `results/archive_24month/`. Station sets differ between versions, so compare the gains, not the raw MAEs.

![Station forecast](docs/app_station_forecast.jpg)

## What's in the project

| Piece | What it does |
|---|---|
| `src/build_dataset.py` | Downloads one monthly zip at a time (2022 and 2023 come as one annual zip of monthly zips each), aggregates trips to `station × hour` with DuckDB, deletes the raw files |
| `src/fetch_weather.py` | Hourly NYC weather from Open-Meteo: observed, plus the day-ahead forecast archive |
| `src/pipeline_config.py` | Data window and split dates in one place |
| `src/common.py`, `src/windows.py` | Shared features and the station × day × rush-window dataset |
| `src/train_eval.py` | Baselines, LightGBM v1, temporal CNN |
| `src/tune_config.py` | Chooses features and hyperparameters on data before Aug 2024 only; writes `results/tuned_config.json` |
| `src/improve.py` | Tuned LightGBM (3-seed average), CNN blend, bootstrap CIs |
| `src/rebalance.py`, `src/rebalance2.py` | Arrivals model, direct net-flow model, top-K rebalancing evaluation, exports serving artifacts |
| `src/rolling_backtest.py` | Six-fold rolling-origin backtest of the forecasts and the rebalancing model (observed and forecast weather) |
| `src/eval_forecast_weather.py`, `src/ablation_weather.py` | Re-evaluation with day-ahead weather forecasts, and a no-weather floor |
| `api/main.py` | FastAPI service |
| `app/streamlit_app.py` | Streamlit map and charts, backed by the API |
| `results/` | Metrics CSVs, serving artifacts, `tuned_config.json`, experiment logs (`logs/` for this version; `archive_24month/` and `archive_12month/` for earlier versions, including a run with a bug I caught, kept for transparency) |

### API

Interactive docs at `http://127.0.0.1:8000/docs`.

| Endpoint | Returns |
|---|---|
| `GET /rebalance?date=&window=AM\|PM&top_k=` | Stations to restock / clear, with forecast, baseline and actual net flow |
| `GET /rebalance/map?date=&window=` | Forecast net flow for all 400 stations |
| `GET /forecast/hourly?station_id=&date=` | 24h forecast vs baseline vs actual, departures and arrivals |
| `GET /stations`, `/dates`, `/health`, `/model-info` | Metadata and metrics (including the rolling backtest) |

## Quickstart

Run the app from the committed backtest artifacts (no data download needed):

```bash
pip install -r requirements.txt
make test      # 8 API tests
make api       # terminal 1: http://127.0.0.1:8000/docs
make app       # terminal 2: http://localhost:8501
```

Or with Docker: `docker compose up --build` (API on :8000, app on :8501). The image builds and both services pass a smoke test (rebuilt and re-checked against the current artifacts).

Reproduce everything from raw data (about 15 GB of downloads, one file at a time, about 4 GB of free disk needed at any moment; roughly 2 hours of compute on a laptop CPU):

```bash
make all       # data -> tune -> train -> improve -> rebalance -> backtest -> weather checks -> test
```

The data window and split dates live in `src/pipeline_config.py` (override with `CITIBIKE_START`, `CITIBIKE_END`, or `CITIBIKE_ROLLING=1` for the last 36 published months).

## Method notes

- **Time-based splits only.** No random splits anywhere. The fixed split is train → 2024-11-15, validation 2024-11-16 → 2024-12-31, test 2025-01-01 → 2025-02-28; the rolling backtest uses expanding windows.
- **No leakage by construction.** Every hourly feature uses demand from at least 24 hours earlier. Statistics computed on training targets (station profiles) were tested and **hurt** validation error, so they were removed; the rolling backtest also drops `station_mean` so no fold sees its own future. The 400 stations are chosen from trips before Sep 2024.
- **Poisson objective** for count targets; L1 regression for net flow, which can be negative.
- **Things that did not help** (kept in the logs): an offset on top of the baseline and the station-by-hour profile features.
- **A choice the rule made for me:** the tuning window (Jun–Jul 2024) preferred the simpler 21-feature set over the richer one (arrivals and city-level lags). On the later Nov–Dec validation days the richer set scored better (MAE 1.957 vs 1.992 with default settings). I kept the pre-registered choice instead of switching with later data in view, so the reported numbers may leave a little accuracy on the table.
- **Selection rules:** features and hyperparameters were chosen on Jun–Jul 2024 data (`src/tune_config.py`); early stopping and blend weights use the Nov–Dec 2024 validation days; the test set and rolling folds were only used for reporting.

## Limitations

- **Backtest, not live.** The API serves forecasts for held-out dates; a live version needs a fresh data feed (e.g. Citi Bike GBFS) and a serving-time feature pipeline.
- **Net flow is a proxy for shortages.** Trip data does not show how many bikes are docked, and real rebalancing also needs truck capacity and routes.
- **Scope:** the 400 busiest stations (about 57% of trips); quieter stations are too sparse to forecast hourly. Weather is the mean of three points across the city.
- **Weather:** forecasts exist in the archive only from Feb 2024, so earlier training rows use observed weather; testing with day-ahead forecasts costs under one point of gain (shown above).

<details>
<summary>Evaluation caveats (for careful readers)</summary>

- I looked at the test-period results while iterating on an earlier 12-month version, although every choice was made on validation data. The current setup (stations and hyperparameters chosen before Sep 2024) removes the other overlaps, but this one cannot be undone.
- Training covers two earlier winters, so cold-weather behavior is better covered than before but still thinly sampled.
- Rolling folds use a single LightGBM (no CNN, no seed averaging), so they are slightly conservative.
- The CNN's weather inputs are observed weather (only the LightGBM models train on forecasts).
- The retrain workflow (`.github/workflows/retrain.yml`) is manual-only and has not yet been run on GitHub; its monthly schedule is switched off until it has had one full test run (about 15 GB of downloads and 2-3 hours on a CPU runner).

</details>

Data: [Citi Bike system data](https://citibikenyc.com/system-data), made available by NYC Bike Share, LLC and Lyft under the [Citi Bike data license agreement](https://www.citibikenyc.com/data-sharing-policy), and weather from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0). This project is independent and not affiliated with or endorsed by Citi Bike.

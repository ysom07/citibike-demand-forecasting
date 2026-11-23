# 🚲 Citi Bike demand forecasting & rebalancing

Day-ahead hourly demand forecasts for the 400 busiest Citi Bike stations in NYC, and a rush-hour **rebalancing planner** that says which stations will run out of bikes (restock) and which will fill up (clear docks).

Built on two years of public trip data (about 80 million trips, Mar 2023 – Feb 2025) plus hourly weather. Everything is evaluated on days **never used for training or tuning**, against a strong seasonal baseline, with bootstrap confidence intervals, the headline gain is re-checked with a rolling-origin backtest over six different months, and again with **real day-ahead weather forecasts** instead of observed weather.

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
| Does the model beat a strong baseline on unseen days? | **Yes: 17% lower hourly error** (95% CI 14.6–20.0%), Jan–Feb 2025 |
| Does it hold with realistic weather inputs? | **Yes: 16%** using real day-ahead weather forecasts; 10.6% with no weather at all |
| Is it luck from one test window? | **No:** better than baseline in 6 of 6 rolling monthly folds (pooled 20–22%) |
| Does it help the rebalancing decision? | **Yes:** rush-hour net-flow error 16–21% lower; top-20 pick precision +3 to +5 points (all intervals above zero) |
| What is it not? | A backtest, not a live system; net flow is a proxy for shortages (see Limitations) |

## Architecture

```
 Citi Bike S3 trip files          Open-Meteo APIs
 (monthly zips, ~80M trips)       (observed + day-ahead forecast weather)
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
  (4-wk avg,        v1 → v2, 3 seeds       168h window, blended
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
 Evaluation                  results/serving/ (Parquet)     CI + monthly retrain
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
- **DuckDB + Parquet** keep 80M trips to a few hundred MB; raw zips are deleted after aggregation.
- **LightGBM with a Poisson objective** because hourly counts are small non-negative integers; it is the main model.
- **Day-ahead features only:** every demand feature is at least 24 hours old, so nothing leaks from the forecast day.
- **Serving from committed artifacts** so anyone can run the API and app without downloading data or retraining.
- **One config file** (`src/pipeline_config.py`) defines the data window and splits, so the monthly retrain workflow can roll the window forward.

## Results

Forecasts are **day-ahead**: they only use demand information available 24 hours before each hour, plus the weather for that hour. The tables below use observed weather; the sections "Realistic weather inputs" and the rolling backtest repeat the key results with real day-ahead weather forecasts, which cost only about one point. The baseline is the strongest simple forecast I tried: the average of the same hour over the previous 4 weeks.

### 1. Hourly departures per station: fixed test set (2025-01-01 → 2025-02-28)

566,400 station-hours. Training covers Mar 2023 – Nov 2024 (one prior winter); validation is 2024-11-16 → 2024-12-31 (early stopping, tuning, blend weights).

| Model | MAE ↓ | WAPE ↓ | MAE gain vs 4-week baseline (95% CI) |
|---|---|---|---|
| Same hour last week | 2.459 | 0.600 | n/a (worse than baseline) |
| **4-week same-hour average (baseline)** | 1.983 | 0.484 | n/a |
| LightGBM v1 | 1.660 | 0.405 | 16.3% (13.4 – 19.3) |
| **LightGBM v2** (extra features, tuned, 3 seeds) | **1.639** | **0.400** | **17.3% (14.6 – 20.0)** |
| Temporal CNN (168h window) | 1.730 | 0.422 | 12.8% (9.4 – 16.3) |
| LightGBM v2 + CNN blend | 1.633 | 0.398 | 17.7% (14.9 – 20.5) |

LightGBM v2 is the main model. With two years of data the CNN adds only about 0.4 points when blended, so it is kept as an experiment, not a requirement. Confidence intervals come from resampling the 59 test days. Hourly counts at one station are small and noisy, so a ~40% WAPE is partly an irreducible floor.

### 2. Does the gain hold across months? Rolling-origin backtest

A single test window could be luck. So six months were each forecast by a model trained **only on earlier data** (train up to 14 days before the month, 14 days for early stopping):

| Test month | 4-week baseline MAE | LightGBM MAE (observed wx) | Gain, observed weather (95% CI) | **Gain, day-ahead forecast weather (95% CI)** |
|---|---|---|---|---|
| Sep 2024 | 3.663 | 3.061 | 16.4% (13.0 – 20.4) | 13.4% (10.7 – 16.8) |
| Oct 2024 | 3.139 | 2.827 | 9.9% (8.1 – 11.8) | 10.4% (8.8 – 12.1) |
| Nov 2024 | 3.748 | 2.498 | 33.3% (23.3 – 42.6) | 32.6% (22.7 – 41.6) |
| Dec 2024 | 2.877 | 1.948 | 32.3% (25.0 – 39.5) | 31.4% (24.3 – 38.2) |
| Jan 2025 | 1.991 | 1.612 | 19.0% (15.4 – 23.4) | 17.8% (13.7 – 22.3) |
| Feb 2025 | 1.974 | 1.666 | 15.6% (12.0 – 19.1) | 13.6% (10.0 – 17.1) |
| **Pooled, 181 test days** | | | **21.8% (18.9 – 25.0)** | **20.5% (17.4 – 23.7)** |

The model beats the baseline in **all six months**, with observed or forecast weather (forecast-weather range 10.4% – 32.6%). The biggest gains are in November and December, when demand falls quickly and a trailing 4-week average lags behind. In steadier months the gain is closer to 10–19%, so the fair headline is "10–20% in steady months, more during seasonal transitions". These folds use one LightGBM model (no CNN, no seed averaging), so they are slightly conservative compared with the table above.

![Rolling backtest](docs/app_rolling_backtest.jpg)

### 3. Rebalancing: forecasting net flow over the rush hours

Trip data cannot show how many bikes are docked, so the planner forecasts **net flow = arrivals − departures** over the morning (06–10) and evening (16–20) windows. Strongly negative means a station drains (needs bikes); strongly positive means it fills up. Each day, the K stations with the most extreme forecast are picked and compared with the K that truly had the biggest imbalance (P@20 = precision at 20; random picks score 0.05).

Fixed test set (Jan–Feb 2025):

| Window | Model | Net-flow MAE ↓ | Drain P@20 ↑ | Fill P@20 ↑ |
|---|---|---|---|---|
| Morning | 4-week average (baseline) | 6.17 | 0.552 | 0.595 |
| Morning | Direct net-flow model | 4.95 | 0.570 | 0.619 |
| Morning | **Blend** (direct + arrivals − departures) | **4.88** | **0.581** | **0.636** |
| Evening | 4-week average (baseline) | 6.71 | 0.518 | 0.417 |
| Evening | Direct net-flow model | 5.74 | 0.549 | 0.445 |
| Evening | **Blend** | **5.66** | **0.563** | **0.466** |

The blend beats the baseline on top-20 precision in all four cases by 3–5 points, with 95% intervals above zero (morning drain +3.0 [1.4, 4.4], morning fill +4.2 [2.4, 5.9], evening drain +4.5 [2.5, 6.4], evening fill +4.9 [3.0, 6.8]). Net-flow error is 16–21% lower.

The same direct model, re-evaluated across the six rolling-origin months, beats the baseline on P@20 in all four cases too (+2.1 to +4.7 points with observed weather, +2.0 to +4.8 with forecast weather; all intervals above zero), with net-flow error 14–16% lower either way.

**Honest read:** the net-flow error improvement is clear, but ranking is a smaller effect, because the 4-week average already knows the usual commuter hubs. The value is in catching day-to-day deviations (weather, holidays, recent trends).

### Realistic weather inputs: how much of the gain depends on weather?

The main tables feed **observed** weather for the forecast hour, but a real day-ahead system only has a weather *forecast*. So the same trained LightGBM was re-evaluated with the forecast Open-Meteo issued **one day earlier** (Previous Runs API, `src/eval_forecast_weather.py`), and also retrained with no weather at all as a floor (`src/ablation_weather.py`). Fixed test set, single-seed LightGBM v2:

| Weather input | Test MAE | Gain vs 4-week baseline (95% CI) |
|---|---|---|
| Observed weather (as in the tables above) | 1.642 | 17.2% (14.5 – 19.9) |
| **Day-ahead forecast weather (realistic)** | 1.665 | **16.1% (13.3 – 19.1)** |
| No weather at all (floor) | 1.773 | 10.6% (7.7 – 13.4) |

Weather is worth about 40% of the headline gain, but real forecasts are good enough to keep nearly all of it: **about 16% is the realistic estimate**, with 10–11% as the weather-free floor. The forecasts are not flattering: over the test period their temperature error averages 1.3 °C and precipitation correlates 0.71 with what actually fell.

The rebalancing results survive the same swap: with forecast weather the blend still beats the baseline on top-20 precision by +3.1, +4.1, +4.3 and +4.7 points (morning drain/fill, evening drain/fill; all intervals above zero), and net-flow error is unchanged (morning 4.90, evening 5.68 vs 4.88 and 5.67 with observed weather).

### What the extra year of data changed

The first version trained on 12 months (Mar 2024 – Feb 2025), so it never saw a winter. Adding Mar 2023 – Feb 2024 raised the LightGBM gain over the baseline from 11.9% to 17.3% on the same test days, and the top-20 precision gains from about 3 to 3–5 points. (Station sets differ slightly between the two runs because the "400 busiest" are recomputed, so compare the gains, not the raw MAEs. The earlier results are kept in `results/archive_12month/`.)

![Station forecast](docs/app_station_forecast.jpg)

## What's in the project

| Piece | What it does |
|---|---|
| `src/build_dataset.py` | Downloads one monthly zip at a time (2023 comes as one annual zip of monthly zips), aggregates trips to `station × hour` with DuckDB, deletes the raw files |
| `src/fetch_weather.py` | Hourly NYC weather from Open-Meteo: observed, plus the day-ahead forecast archive |
| `src/pipeline_config.py` | Data window and split dates in one place |
| `src/common.py`, `src/windows.py` | Shared features and the station × day × rush-window dataset |
| `src/train_eval.py` | Baselines, LightGBM v1, temporal CNN |
| `src/improve.py` | LightGBM v2 (new features, tuning on validation, seed averaging), CNN blend, bootstrap CIs |
| `src/rebalance.py`, `src/rebalance2.py` | Arrivals model, direct net-flow model, top-K rebalancing evaluation, exports serving artifacts |
| `src/rolling_backtest.py` | Six-fold rolling-origin backtest of the forecasts and the rebalancing model (observed and forecast weather) |
| `src/eval_forecast_weather.py`, `src/ablation_weather.py` | Re-evaluation with day-ahead weather forecasts, and a no-weather floor |
| `api/main.py` | FastAPI service |
| `app/streamlit_app.py` | Streamlit map and charts, backed by the API |
| `results/` | Metrics CSVs, serving artifacts, experiment logs (including a run with a bug I caught, kept for transparency) |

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

Or with Docker: `docker compose up --build` (API on :8000, app on :8501). The image builds and both services pass a smoke test.

Reproduce everything from raw data (about 11 GB of downloads, one file at a time, about 4 GB of free disk needed at any moment; roughly 70 minutes of compute on a laptop CPU):

```bash
make all       # data -> train -> improve -> rebalance -> backtest -> test
```

The data window and split dates live in `src/pipeline_config.py` (override with `CITIBIKE_START`, `CITIBIKE_END`, or `CITIBIKE_ROLLING=1` for the last 24 published months).

## Method notes

- **Time-based splits only.** No random splits anywhere. The fixed split is train → 2024-11-15, validation 2024-11-16 → 2024-12-31, test 2025-01-01 → 2025-02-28; the rolling backtest uses expanding windows.
- **No leakage by construction.** Every hourly feature uses demand from at least 24 hours earlier. Statistics computed on training targets (station profiles) were tested and **hurt** validation error, so they were removed; the rolling backtest also drops `station_mean` so no fold sees its own future.
- **Poisson objective** for count targets; L1 regression for net flow, which can be negative.
- **Things that did not help** (kept in the logs): an offset on top of the baseline, and the station-by-hour profile features. The 24-month rerun used a reduced search (2 feature sets, 2 hyperparameter settings) because the full 12-month search had already ruled out the rest.
- **Selection rules:** all choices (features, hyperparameters, blend weights) were made on validation data; the test set was only used for reporting.

## Limitations

- **Weather forecasts are evaluated, not trained on.** Models are trained on observed weather and fed day-ahead forecasts at test time, because the forecast archive is only complete from Feb 2024. Training on forecasts could recover part of the ~1 point it costs. One weather point (Central Park) is used for all stations.
- **Mild optimism in the evaluation setup.** (1) The 400 stations were chosen by total trips over the whole window, which includes the test days (the baseline is scored on the same stations, so comparisons stay fair). (2) Hyperparameters and feature choices came from earlier validation on Nov–Dec 2024, which overlaps the Nov/Dec rolling folds. (3) I looked at test results while iterating on the 12-month version, although every choice was made on validation data. The Sep and Oct folds, which no tuning touched, still show gains of 16% and 10%.
- **Backtest, not live.** The API serves forecasts for held-out dates. A live version needs a fresh data feed (e.g. the Citi Bike GBFS feed) and a feature pipeline at serving time.
- **Net flow is a proxy for shortages.** Real rebalancing also needs each station's current stock, truck capacity and routes.
- **400 stations** (about 56% of trips). Quiet stations are too sparse to forecast hourly.
- **One prior winter in training.** The fixed test is a second winter, so cold-weather behavior is better covered than before but still thinly sampled.
- **Rolling folds use one model.** They do not include the CNN or seed averaging, and hyperparameters were fixed from the earlier tuning.
- The retrain workflow (`.github/workflows/retrain.yml`) is written but has not yet been run on GitHub; it runs monthly because Citi Bike publishes monthly files.

Data: [Citi Bike system data](https://citibikenyc.com/system-data) (public) and [Open-Meteo](https://open-meteo.com/) weather archive.

PY ?= python3
# Data window comes from src/pipeline_config.py (defaults: Mar 2022 - Feb 2025, 36 months).
# Use the last 36 published months instead:  CITIBIKE_ROLLING=1 make all
START_MONTH := $(shell $(PY) src/pipeline_config.py start_month)
END_MONTH   := $(shell $(PY) src/pipeline_config.py end_month)
START_DATE  := $(shell $(PY) src/pipeline_config.py start_date)
END_DATE    := $(shell $(PY) src/pipeline_config.py end_date)

.PHONY: install data tune train improve rebalance backtest weather-checks all api app test docker

install:
	$(PY) -m pip install -r requirements.txt

# Downloads one monthly zip at a time (~0.4-1 GB each; 2022 and 2023 come as one annual zip each), aggregates to
# station x hour, deletes the zips. ~15 GB of downloads in total, ~4 GB of free disk needed at any moment.
data:
	$(PY) src/build_dataset.py months $(START_MONTH) $(END_MONTH)
	$(PY) src/build_dataset.py combine
	$(PY) src/fetch_weather.py $(START_DATE) $(END_DATE)
	$(PY) src/fetch_weather.py $(START_DATE) $(END_DATE) forecast

# Choose features/hyperparameters on data before the first rolling fold (Sep 2024); writes results/tuned_config.json
tune:
	$(PY) src/tune_config.py

# Baselines + LightGBM v1 + temporal CNN (the CNN takes ~20-25 min on CPU)
train:
	$(PY) src/train_eval.py

# LightGBM v2 (features, tuning, seeds), CNN blend, bootstrap confidence intervals
improve:
	$(PY) src/improve.py

# Arrivals model, direct net-flow model, top-K rebalancing evaluation, exports results/serving/
rebalance:
	$(PY) src/rebalance.py
	$(PY) src/rebalance2.py

# Rolling-origin backtest: six expanding-window folds (Sep 2024 - Feb 2025) to check the gain holds across months
backtest:
	$(PY) src/rolling_backtest.py

# Re-evaluate with day-ahead weather forecasts instead of observed weather, and the no-weather floor
weather-checks:
	$(PY) src/eval_forecast_weather.py
	$(PY) src/ablation_weather.py

all: data tune train improve rebalance backtest weather-checks test

api:
	$(PY) -m uvicorn api.main:app --reload

app:
	$(PY) -m streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest tests -q

docker:
	docker compose up --build

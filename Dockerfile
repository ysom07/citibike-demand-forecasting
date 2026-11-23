# Serves the API and the Streamlit app from the committed backtest artifacts (no training data needed).
FROM python:3.13-slim

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY api ./api
COPY app ./app
COPY results/serving ./results/serving
COPY results/*.csv ./results/

ENV CITIBIKE_SERVING_DIR=/app/results/serving
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

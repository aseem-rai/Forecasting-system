# Forecasting System

## Overview
This project implements an end-to-end time series forecasting system that:

- trains multiple forecasting models
- compares and selects the best model
- exposes predictions through a REST API
- is designed like a production backend service

## Structure

- `src/data_processing.py`: data ingestion, cleaning, feature engineering, and time-series split
- `src/models.py`: model training and forecasting wrappers for SARIMA, Prophet, XGBoost, and LSTM
- `src/model_selection.py`: evaluation, comparison, and selection logic
- `src/train.py`: end-to-end training pipeline
- `src/api.py`: FastAPI prediction service

## Getting Started

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Place the historical dataset in the project root or `data/`.

3. Train models with the provided Excel file:

```bash
python -m src.train --data-path "Forecasting Case- Study.xlsx"
```

4. Run the API:

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

4. Run the API:

```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

## Notes

- The solution uses lag features, rolling statistics, seasonal encoding, and holiday flags.
- A time-series train/validation split is applied to avoid leakage.

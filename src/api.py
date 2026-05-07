from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import json
import joblib
import pandas as pd
from tensorflow.keras.models import load_model

from src.data_processing import load_data, get_forecast_frame
from src.models import (
    forecast_sarima,
    forecast_prophet,
    forecast_xgboost_recursive,
    forecast_lstm,
)


class ForecastRequest(BaseModel):
    state: str
    history_path: str
    forecast_days: int = 56


app = FastAPI(title="Forecasting System API")

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
REGISTRY_PATH = ARTIFACTS_DIR / "best_registry.json"


def _load_registry() -> dict:
    if not REGISTRY_PATH.exists():
        raise HTTPException(status_code=500, detail="Model registry not found. Train the system first.")
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _load_state_model(state: str):
    registry = _load_registry()
    state_key = state.replace(" ", "_")
    if state_key not in registry:
        raise HTTPException(status_code=404, detail=f"No model registered for state '{state}'.")

    entry = registry[state_key]
    model_path = ARTIFACTS_DIR / entry["artifact_path"]
    if not model_path.exists():
        raise HTTPException(status_code=500, detail=f"Model artifact missing: {model_path}")

    model_format = entry.get("model_format", "joblib")
    if model_format == "keras" or model_path.suffix in {".h5", ".keras", ".hdf5"}:
        model = load_model(model_path)
    else:
        model = joblib.load(model_path)
    return model, entry


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: ForecastRequest):
    model, entry = _load_state_model(request.state)
    history = load_data(request.history_path)
    state_history = history[history["state"] == request.state].sort_values("date").reset_index(drop=True)
    if state_history.empty:
        raise HTTPException(status_code=404, detail="State history not found in the provided dataset.")

    model_name = entry["best_model"]
    if model_name == "sarima":
        forecast = forecast_sarima(model, request.forecast_days)
    elif model_name == "prophet":
        future = get_forecast_frame(state_history, request.forecast_days)
        forecast = forecast_prophet(model, future)
    elif model_name == "xgboost":
        forecast = forecast_xgboost_recursive(model, state_history, entry.get("feature_cols", []), request.forecast_days)
    elif model_name == "lstm":
        forecast = forecast_lstm(model, state_history, entry.get("feature_cols", []), request.forecast_days)
    else:
        raise HTTPException(status_code=501, detail=f"Forecasting not implemented for model '{model_name}'.")

    return {"state": request.state, "model": model_name, "forecast": forecast.tolist()}

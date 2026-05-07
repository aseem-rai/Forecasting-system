import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mape": mean_absolute_percentage_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def compare_models(results: dict) -> str:
    best_model = min(results, key=lambda key: results[key]["mape"])
    return best_model


def assemble_forecast_frame(df: pd.DataFrame, model_name: str, predictions: np.ndarray, date_col: str = "date") -> pd.DataFrame:
    return pd.DataFrame({date_col: df[date_col].values, "model": model_name, "forecast": predictions})

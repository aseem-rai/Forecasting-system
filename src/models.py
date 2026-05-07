import numpy as np
import pandas as pd
import holidays
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping


def train_sarima(train_df: pd.DataFrame, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7), value_col: str = "sales"):
    model = SARIMAX(train_df[value_col], order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit(disp=False)
    return fitted


def forecast_sarima(model, steps: int):
    return model.get_forecast(steps=steps).predicted_mean


def train_prophet(train_df: pd.DataFrame, date_col: str = "date", value_col: str = "sales"):
    df = train_df[[date_col, value_col]].rename(columns={date_col: "ds", value_col: "y"})
    model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
    model.fit(df)
    return model


def forecast_prophet(model, future_df: pd.DataFrame, date_col: str = "date") -> np.ndarray:
    future = future_df[[date_col]].rename(columns={date_col: "ds"})
    forecast = model.predict(future)
    return forecast["yhat"].values


def train_xgboost(train_df: pd.DataFrame, feature_cols: list[str], value_col: str = "sales"):
    model = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
    model.fit(train_df[feature_cols], train_df[value_col])
    return model


def forecast_xgboost(model, df: pd.DataFrame, feature_cols: list[str]):
    return model.predict(df[feature_cols])


def _make_date_features(date: pd.Timestamp, country: str = "US") -> dict:
    calendar = holidays.CountryHoliday(country)
    return {
        "day_of_week": date.weekday(),
        "month": date.month,
        "day_of_month": date.day,
        "week_of_year": int(date.isocalendar().week),
        "is_holiday": 1 if date.date() in calendar else 0,
    }


def _make_recursive_feature_vector(prior_sales: list[float], next_date: pd.Timestamp, feature_cols: list[str], country: str = "US") -> dict:
    row = {}
    prior = np.array(prior_sales, dtype=float) if prior_sales else np.array([], dtype=float)
    base = _make_date_features(next_date, country)
    for key, value in base.items():
        if key in feature_cols:
            row[key] = value

    if "lag_1" in feature_cols:
        row["lag_1"] = float(prior[-1]) if len(prior) >= 1 else 0.0
    if "lag_7" in feature_cols:
        row["lag_7"] = float(prior[-7]) if len(prior) >= 7 else (float(prior[-1]) if len(prior) >= 1 else 0.0)
    if "lag_30" in feature_cols:
        row["lag_30"] = float(prior[-30]) if len(prior) >= 30 else (float(prior[-1]) if len(prior) >= 1 else 0.0)

    if "rolling_mean_7" in feature_cols:
        row["rolling_mean_7"] = float(np.mean(prior[-7:])) if len(prior) >= 1 else 0.0
    if "rolling_std_7" in feature_cols:
        row["rolling_std_7"] = float(np.std(prior[-7:], ddof=0)) if len(prior) >= 1 else 0.0
    if "rolling_mean_30" in feature_cols:
        row["rolling_mean_30"] = float(np.mean(prior[-30:])) if len(prior) >= 1 else 0.0
    if "rolling_std_30" in feature_cols:
        row["rolling_std_30"] = float(np.std(prior[-30:], ddof=0)) if len(prior) >= 1 else 0.0

    return row


def forecast_xgboost_recursive(model, history_df: pd.DataFrame, feature_cols: list[str], forecast_steps: int = 56, date_col: str = "date", country: str = "US") -> np.ndarray:
    history = history_df[[date_col, "sales"]].sort_values(date_col).reset_index(drop=True).copy()
    forecasts = []
    prior_sales = history["sales"].tolist()
    last_date = history.at[len(history) - 1, date_col]
    for step in range(forecast_steps):
        next_date = last_date + pd.Timedelta(days=step + 1)
        feature_row = _make_recursive_feature_vector(prior_sales, next_date, feature_cols, country)
        x = pd.DataFrame([feature_row])[feature_cols]
        yhat = float(model.predict(x)[0])
        forecasts.append(yhat)
        prior_sales.append(yhat)
    return np.array(forecasts)


def build_lstm_model(input_shape: tuple[int, int]):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(64, activation="tanh"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def create_lstm_sequences(df: pd.DataFrame, feature_cols: list[str], target_col: str = "sales", window_size: int = 30):
    values = df[feature_cols + [target_col]].values
    X, y = [], []
    for i in range(window_size, len(values)):
        X.append(values[i - window_size:i, :-1])
        y.append(values[i, -1])
    return np.array(X), np.array(y)


def train_lstm(train_df: pd.DataFrame, feature_cols: list[str], target_col: str = "sales", window_size: int = 30):
    X, y = create_lstm_sequences(train_df, feature_cols, target_col, window_size)
    if X.size == 0:
        raise ValueError("Not enough rows to create LSTM sequences. Add more historical data or lower window_size.")
    model = build_lstm_model((X.shape[1], X.shape[2]))
    early = EarlyStopping(patience=10, restore_best_weights=True)
    model.fit(X, y, epochs=50, batch_size=32, validation_split=0.1, callbacks=[early], verbose=0)
    return model


def forecast_lstm(model, history_df: pd.DataFrame, feature_cols: list[str], forecast_steps: int = 56, window_size: int = 30, date_col: str = "date", country: str = "US"):
    history = history_df[[date_col, "sales"]].sort_values(date_col).reset_index(drop=True).copy()
    if len(history) < window_size:
        raise ValueError("Not enough history for LSTM forecasting.")

    prior_sales = history["sales"].tolist()
    last_date = history.at[len(history) - 1, date_col]

    rolling = []
    for idx in range(len(history) - window_size, len(history)):
        date = history.at[idx, date_col]
        feature_row = _make_recursive_feature_vector(prior_sales[:idx], date, feature_cols, country)
        rolling.append(np.array([feature_row[col] for col in feature_cols], dtype=float))

    forecasts = []
    for step in range(forecast_steps):
        next_date = last_date + pd.Timedelta(days=step + 1)
        feature_row = _make_recursive_feature_vector(prior_sales, next_date, feature_cols, country)
        x = np.array(rolling, dtype=float).reshape(1, window_size, len(feature_cols))
        yhat = float(model.predict(x, verbose=0)[0, 0])
        forecasts.append(yhat)
        prior_sales.append(yhat)

        rolling.append(np.array([feature_row[col] for col in feature_cols], dtype=float))
        rolling.pop(0)

    return np.array(forecasts)

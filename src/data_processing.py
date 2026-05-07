import pandas as pd
import numpy as np
from pathlib import Path
import holidays


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    lower_map = {col.lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def load_data(
    file_path: str,
    date_col: str = "date",
    group_col: str = "state",
    value_col: str = "sales",
    category_col: str | None = None,
    category_value: str | None = None,
) -> pd.DataFrame:
    path = Path(file_path)
    if path.suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Unsupported file type. Use CSV or Excel.")

    date_column = _find_column(df, [date_col, "date", "ds", "timestamp", "time"])
    group_column = _find_column(df, [group_col, "state", "region", "territory"])
    value_column = _find_column(df, [value_col, "sales", "total", "value", "amount"])

    if date_column is None:
        raise ValueError("Unable to detect a date column in the dataset.")
    if group_column is None:
        raise ValueError("Unable to detect a state/group column in the dataset.")
    if value_column is None:
        raise ValueError("Unable to detect a sales/value column in the dataset.")

    rename_map = {date_column: "date", group_column: "state", value_column: "sales"}
    if category_col is not None:
        category_column = _find_column(df, [category_col, "category"])
        if category_column is None:
            raise ValueError("Unable to detect the category column in the dataset.")
        rename_map[category_column] = "category"

    df = df.rename(columns=rename_map)
    if category_col is not None and category_value is not None:
        df = df[df["category"] == category_value]

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["state", "date"]) 
    df = df.groupby(["state", "date"], as_index=False)["sales"].sum()
    return df


def normalize_calendar(
    df: pd.DataFrame,
    date_col: str = "date",
    group_col: str = "state",
    value_col: str = "sales",
) -> pd.DataFrame:
    states = df[group_col].unique()
    full = []
    for state in states:
        subset = df[df[group_col] == state].copy()
        idx = pd.date_range(subset[date_col].min(), subset[date_col].max(), freq="D")
        subset = subset.set_index(date_col).reindex(idx).rename_axis(date_col).reset_index()
        subset[group_col] = state
        subset[value_col] = subset[value_col].interpolate(method="linear").fillna(0)
        full.append(subset)
    return pd.concat(full, ignore_index=True)


def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df["day_of_week"] = df[date_col].dt.weekday
    df["month"] = df[date_col].dt.month
    df["day_of_month"] = df[date_col].dt.day
    df["week_of_year"] = df[date_col].dt.isocalendar().week.astype(int)
    return df


def add_holiday_flags(df: pd.DataFrame, date_col: str = "date", country: str = "US") -> pd.DataFrame:
    calendar = holidays.CountryHoliday(country)
    df["is_holiday"] = df[date_col].dt.date.apply(lambda d: 1 if d in calendar else 0)
    return df


def add_lag_features(
    df: pd.DataFrame,
    value_col: str = "sales",
    group_col: str = "state",
    lags=None,
    window_sizes=None,
) -> pd.DataFrame:
    if lags is None:
        lags = [1, 7, 30]
    if window_sizes is None:
        window_sizes = [7, 30]

    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_col)[value_col].shift(lag)

    for window in window_sizes:
        df[f"rolling_mean_{window}"] = (
            df.groupby(group_col)[value_col].shift(1).rolling(window=window, min_periods=1).mean().reset_index(level=0, drop=True)
        )
        df[f"rolling_std_{window}"] = (
            df.groupby(group_col)[value_col].shift(1).rolling(window=window, min_periods=1).std().reset_index(level=0, drop=True).fillna(0)
        )

    return df


def prepare_features(df: pd.DataFrame, value_col: str = "sales", group_col: str = "state") -> pd.DataFrame:
    df = add_time_features(df)
    df = add_holiday_flags(df)
    df = add_lag_features(df, value_col=value_col, group_col=group_col)
    df = df.dropna(subset=[f"lag_{lag}" for lag in [1, 7, 30]])
    return df


def train_validation_split(df: pd.DataFrame, date_col: str = "date", validation_days: int = 56) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df[date_col].max() - pd.Timedelta(days=validation_days)
    train = df[df[date_col] <= cutoff].copy()
    validation = df[df[date_col] > cutoff].copy()
    return train, validation


def get_forecast_frame(df: pd.DataFrame, forecast_days: int = 56, date_col: str = "date") -> pd.DataFrame:
    last_date = df[date_col].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days, freq="D")
    return pd.DataFrame({date_col: future_dates})

import argparse
import json
from pathlib import Path
import joblib
import pandas as pd

from src.data_processing import load_data, normalize_calendar, prepare_features, train_validation_split
from src.models import (
    train_sarima,
    train_prophet,
    train_xgboost,
    train_lstm,
    forecast_sarima,
    forecast_prophet,
    forecast_xgboost,
    forecast_lstm,
)
from src.model_selection import evaluate_forecast, compare_models


def build_feature_set(df: pd.DataFrame) -> list[str]:
    features = [
        "day_of_week",
        "month",
        "day_of_month",
        "week_of_year",
        "is_holiday",
        "lag_1",
        "lag_7",
        "lag_30",
        "rolling_mean_7",
        "rolling_std_7",
        "rolling_mean_30",
        "rolling_std_30",
    ]
    return [col for col in features if col in df.columns]


def main(data_path: str, output_dir: str, validation_days: int = 56):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path, category_col="Category", category_value=None)

    summary_rows = []
    registry = {}

    for state in sorted(df["state"].unique()):
        print(f"Training models for state: {state}")
        state_df = df[df["state"] == state].copy()
        state_df = normalize_calendar(state_df, group_col="state", value_col="sales")
        state_df = prepare_features(state_df, value_col="sales", group_col="state")

        train_df, val_df = train_validation_split(state_df, validation_days=validation_days)
        if train_df.empty or val_df.empty:
            print(f"  Unable to split data for state {state}; skipping.")
            continue

        feature_cols = build_feature_set(train_df)
        state_results = {}
        state_models = {}

        try:
            print("  Training SARIMA...")
            sarima_model = train_sarima(train_df)
            sarima_preds = forecast_sarima(sarima_model, len(val_df))
            state_results["sarima"] = evaluate_forecast(val_df["sales"].values, sarima_preds)
            state_models["sarima"] = sarima_model
        except Exception as exc:
            print(f"    SARIMA failed for {state}: {exc}")

        try:
            print("  Training Prophet...")
            prophet_model = train_prophet(train_df)
            prophet_preds = forecast_prophet(prophet_model, val_df)
            state_results["prophet"] = evaluate_forecast(val_df["sales"].values, prophet_preds)
            state_models["prophet"] = prophet_model
        except Exception as exc:
            print(f"    Prophet failed for {state}: {exc}")

        if feature_cols:
            try:
                print("  Training XGBoost...")
                xgb_model = train_xgboost(train_df, feature_cols)
                xgb_preds = forecast_xgboost(xgb_model, val_df, feature_cols)
                state_results["xgboost"] = evaluate_forecast(val_df["sales"].values, xgb_preds)
                state_models["xgboost"] = xgb_model
            except Exception as exc:
                print(f"    XGBoost failed for {state}: {exc}")

            if len(train_df) >= 40:
                try:
                    print("  Training LSTM...")
                    lstm_model = train_lstm(train_df, feature_cols)
                    lstm_preds = forecast_lstm(lstm_model, train_df, feature_cols, forecast_steps=len(val_df))
                    state_results["lstm"] = evaluate_forecast(val_df["sales"].values, lstm_preds)
                    state_models["lstm"] = lstm_model
                except Exception as exc:
                    print(f"    LSTM failed for {state}: {exc}")
            else:
                print(f"    Skipping LSTM for {state} because training history is too short.")
        else:
            print(f"    Skipping XGBoost and LSTM for {state} because no feature columns are available.")

        if not state_results:
            print(f"  No valid models were trained for {state}.")
            continue

        best_model_name = compare_models(state_results)
        best_model = state_models[best_model_name]
        state_dir = output_path / state.replace(" ", "_")
        state_dir.mkdir(parents=True, exist_ok=True)

        artifact_filename = "best_model.pkl"
        model_format = "joblib"
        if best_model_name == "lstm":
            artifact_filename = "best_model.keras"
            best_model.save(state_dir / artifact_filename)
            model_format = "keras"
        else:
            joblib.dump(best_model, state_dir / artifact_filename)

        metadata = {
            "best_model": best_model_name,
            "feature_cols": feature_cols,
            "artifact_path": str((state_dir / artifact_filename).relative_to(output_path)),
            "model_format": model_format,
        }
        with open(state_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

        comparison_df = pd.DataFrame.from_dict(state_results, orient="index")
        comparison_df.to_csv(state_dir / "model_comparison.csv")

        for model_name, metrics in state_results.items():
            summary_rows.append({
                "state": state,
                "model": model_name,
                "mape": metrics["mape"],
                "rmse": metrics["rmse"],
            })

        registry[state.replace(" ", "_")] = {
            "best_model": best_model_name,
            "artifact_path": str((state_dir / artifact_filename).relative_to(output_path)),
            "feature_cols": feature_cols,
            "model_format": model_format,
        }

        print(f"  Best model for {state}: {best_model_name}")

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(output_path / "evaluation_results.csv", index=False)
        with open(output_path / "best_registry.json", "w", encoding="utf-8") as handle:
            json.dump(registry, handle, indent=2)
        print("Saved best model registry and evaluation summary.")
    else:
        print("No models were saved because no state produced a valid result.")

    print("Training pipeline finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train forecasting models for each state and select the best model.")
    parser.add_argument("--data-path", required=True, help="Path to the sales dataset (CSV or Excel).")
    parser.add_argument("--output-dir", default="artifacts", help="Directory where trained models and evaluation results are saved.")
    parser.add_argument("--validation-days", type=int, default=56, help="Number of days held out for validation.")
    args = parser.parse_args()
    main(args.data_path, args.output_dir, validation_days=args.validation_days)

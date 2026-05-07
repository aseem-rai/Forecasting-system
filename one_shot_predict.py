import json
from pathlib import Path
import pandas as pd
import numpy as np
import requests
import subprocess
import time
import signal
import sys

from src.train import main as train_main

DATA_PATH = "Forecasting Case- Study.xlsx"
ARTIFACT_DIR = Path("artifacts")
FORECAST_DAYS = 56
VALIDATION_DAYS = 56
API_URL = "http://127.0.0.1:8000"
API_PROCESS = None


def ensure_artifacts():
    registry_file = ARTIFACT_DIR / "best_registry.json"
    if not registry_file.exists():
        print("Training forecasting models...")
        train_main(DATA_PATH, str(ARTIFACT_DIR), validation_days=VALIDATION_DAYS)
    else:
        print("Artifacts already exist, skipping training.")


def load_registry():
    registry_path = ARTIFACT_DIR / "best_registry.json"
    with open(registry_path, "r", encoding="utf-8") as f:
        return json.load(f)


def start_api_server():
    global API_PROCESS
    print("Starting API server...")
    API_PROCESS = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    time.sleep(3)  # Wait for server to start
    
    # Verify server is running
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        if resp.status_code == 200:
            print("API server is ready!\n")
            return True
    except Exception as e:
        print(f"Failed to connect to API: {e}")
        return False
    
    return False


def stop_api_server():
    global API_PROCESS
    if API_PROCESS:
        print("\nShutting down API server...")
        API_PROCESS.send_signal(signal.SIGTERM)
        try:
            API_PROCESS.wait(timeout=5)
        except subprocess.TimeoutExpired:
            API_PROCESS.kill()
        print("API server stopped.")


def run_all_predictions():
    registry = load_registry()
    results = []

    print(f"Running forecasts for {len(registry)} states via REST API...\n")

    for i, (state_key, entry) in enumerate(registry.items(), 1):
        state_name = state_key.replace("_", " ")
        try:
            payload = {
                "state": state_name,
                "history_path": DATA_PATH,
                "forecast_days": FORECAST_DAYS
            }
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
            
            if resp.status_code == 200:
                result = resp.json()
                forecast_values = result["forecast"]
                results.append({
                    "State": state_name,
                    "Model": result["model"],
                    "Forecast_Avg": np.mean(forecast_values),
                    "Forecast_Min": np.min(forecast_values),
                    "Forecast_Max": np.max(forecast_values),
                    "Forecast_Std": np.std(forecast_values),
                })
                
                print(f"[{i}/{len(registry)}] {state_name:20s} | Model: {result['model']:10s} | Avg: ${np.mean(forecast_values):.2f} | Range: [${np.min(forecast_values):.2f}, ${np.max(forecast_values):.2f}]")
            else:
                print(f"[{i}/{len(registry)}] {state_name:20s} | ERROR: HTTP {resp.status_code} - {resp.text}")
        except Exception as e:
            print(f"[{i}/{len(registry)}] {state_name:20s} | ERROR: {str(e)}")

    return pd.DataFrame(results)


def display_comparison(df):
    print("\n" + "=" * 100)
    print("FORECAST COMPARISON ACROSS ALL STATES (via REST API)")
    print("=" * 100)
    print(df.to_string(index=False))
    
    print("\n" + "=" * 100)
    print("SUMMARY STATISTICS")
    print("=" * 100)
    print(f"States forecasted: {len(df)}")
    print(f"\nAverage Forecast Value (mean across all states):")
    print(f"  Mean: ${df['Forecast_Avg'].mean():.2f}")
    print(f"  Min:  ${df['Forecast_Avg'].min():.2f} (State: {df.loc[df['Forecast_Avg'].idxmin(), 'State']})")
    print(f"  Max:  ${df['Forecast_Avg'].max():.2f} (State: {df.loc[df['Forecast_Avg'].idxmax(), 'State']})")
    
    print(f"\nModel Distribution:")
    model_counts = df['Model'].value_counts()
    for model, count in model_counts.items():
        print(f"  {model:10s}: {count:3d} states")
    
    df.to_csv(ARTIFACT_DIR / "forecast_comparison.csv", index=False)
    print(f"\nComparison saved to: artifacts/forecast_comparison.csv")


if __name__ == "__main__":
    try:
        ensure_artifacts()
        
        if not start_api_server():
            print("Failed to start API server. Exiting.")
            sys.exit(1)
        
        comparison_df = run_all_predictions()
        display_comparison(comparison_df)
    finally:
        stop_api_server()



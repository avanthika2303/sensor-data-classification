r"""
performance.py
--------------
Measures model performance (speed) fairly for all three models:
- Training time (seconds)
- Average prediction latency over repeated runs (seconds)
- Prediction time per record (milliseconds)

Uses time.perf_counter() for high-resolution timing.

Run from project root:
    .\.venv\Scripts\python.exe src/performance.py
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_loader import load_combined_dataset
from preprocessing import FEATURE_COLUMNS, build_numeric_preprocessor, create_time_based_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Build fresh (untrained) models for fair timing comparisons."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_numeric_preprocessor(FEATURE_COLUMNS, scale=True)),
                ("classifier", LogisticRegression(random_state=random_state, max_iter=1000)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_numeric_preprocessor(FEATURE_COLUMNS, scale=False)),
                ("classifier", DecisionTreeClassifier(random_state=random_state)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_numeric_preprocessor(FEATURE_COLUMNS, scale=False)),
                ("classifier", RandomForestClassifier(random_state=random_state, n_estimators=100)),
            ]
        ),
    }


def measure_performance(test_size: float = 0.2, random_state: int = 42, prediction_runs: int = 50) -> pd.DataFrame:
    """Measure training and prediction timing for each model."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_combined_dataset()
    split = create_time_based_split(raw_df, test_size=test_size)
    X_train, X_test = split["X_train"], split["X_test"]
    y_train = split["y_train"]

    models = build_models(random_state=random_state)
    rows = []

    for name, model in models.items():
        print(f"\n=== {name} ===")

        # Training time (fresh model, same training data)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - start

        # Warm-up prediction (avoids one-time overhead skewing latency)
        _ = model.predict(X_test)

        # Prediction latency: run multiple times for a stable average
        run_times = []
        last_pred = None
        for _ in range(prediction_runs):
            start = time.perf_counter()
            last_pred = model.predict(X_test)
            run_times.append(time.perf_counter() - start)

        avg_prediction_latency = sum(run_times) / len(run_times)
        prediction_time_per_record_ms = (avg_prediction_latency / len(X_test)) * 1000
        total_test_records = len(X_test)

        row = {
            "Model": name,
            "Training Time (s)": training_time,
            "Avg Prediction Latency (s)": avg_prediction_latency,
            "Prediction Time per Record (ms)": prediction_time_per_record_ms,
            "Prediction Runs": prediction_runs,
            "Test Records": total_test_records,
        }
        rows.append(row)

        print(f"Training time: {training_time:.6f} s")
        print(f"Avg prediction latency ({prediction_runs} runs): {avg_prediction_latency:.6f} s")
        print(f"Prediction time per record: {prediction_time_per_record_ms:.6f} ms")
        print(f"Test records: {total_test_records}")

        # Save the freshly trained model too (keeps saved models consistent with timed run)
        model_path = MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(model, model_path)

    perf_df = pd.DataFrame(rows)

    # Merge with evaluation metrics if available.
    eval_path = RESULTS_DIR / "evaluation_metrics.csv"
    if eval_path.exists():
        eval_df = pd.read_csv(eval_path)
        report_df = eval_df.merge(perf_df, on="Model", how="left")
    else:
        report_df = perf_df

    report_path = RESULTS_DIR / "performance_report.csv"
    report_df.to_csv(report_path, index=False)
    print(f"\nSaved performance report to: {report_path}")

    # Also save timing-only CSV for clarity.
    timing_path = RESULTS_DIR / "timing_results.csv"
    perf_df.to_csv(timing_path, index=False)
    print(f"Saved timing results to: {timing_path}")

    print("\n=== PERFORMANCE COMPARISON ===")
    print(perf_df.to_string(index=False))
    return perf_df


if __name__ == "__main__":
    measure_performance(test_size=0.2, random_state=42, prediction_runs=50)

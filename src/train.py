r"""
train.py
--------
Trains three classification models for room occupancy prediction:
1. Logistic Regression (with scaling pipeline)
2. Decision Tree Classifier
3. Random Forest Classifier

For each model we:
- build the model (with preprocessing pipeline where needed)
- train with model.fit(X_train, y_train)
- generate predictions with model.predict(X_test)
- save the trained pipeline/model to the models/ folder

Run from project root:
    .\.venv\Scripts\python.exe src/train.py
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_loader import load_combined_dataset
from preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_numeric_preprocessor,
    create_time_based_split,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create the 3 ML models as pipelines.

    Logistic Regression gets feature scaling (StandardScaler) because it is
    sensitive to feature magnitudes. Tree-based models do not require scaling.
    """
    logistic_regression = Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor(FEATURE_COLUMNS, scale=True)),
            (
                "classifier",
                LogisticRegression(random_state=random_state, max_iter=1000),
            ),
        ]
    )

    decision_tree = Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor(FEATURE_COLUMNS, scale=False)),
            (
                "classifier",
                DecisionTreeClassifier(random_state=random_state),
            ),
        ]
    )

    random_forest = Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor(FEATURE_COLUMNS, scale=False)),
            (
                "classifier",
                RandomForestClassifier(random_state=random_state, n_estimators=100),
            ),
        ]
    )

    return {
        "logistic_regression": logistic_regression,
        "decision_tree": decision_tree,
        "random_forest": random_forest,
    }


def train_and_save_models(test_size: float = 0.2, random_state: int = 42) -> dict:
    """Load data, split, train all models, save them, and return results."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load and split data (time-based split to avoid leakage).
    raw_df = load_combined_dataset()
    split = create_time_based_split(raw_df, test_size=test_size)
    X_train, X_test = split["X_train"], split["X_test"]
    y_train, y_test = split["y_train"], split["y_test"]

    models = build_models(random_state=random_state)
    results = {}

    for name, model in models.items():
        print(f"\n=== Training: {name} ===")

        # 2) Train the model.
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_seconds = time.perf_counter() - start

        # 3) Generate predictions on the test set.
        predictions = model.predict(X_test)

        # 4) Save the trained pipeline/model.
        model_path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)

        # Quick sanity check: reload the model.
        loaded_model = joblib.load(model_path)
        loaded_predictions = loaded_model.predict(X_test.head(3))

        results[name] = {
            "model_name": name,
            "model_path": str(model_path),
            "train_time_seconds": train_time_seconds,
            "test_predictions_sample": predictions[:10].tolist(),
            "y_test_sample": y_test.head(10).tolist(),
            "reloaded_sample_predictions": loaded_predictions.tolist(),
        }

        print(f"Training time: {train_time_seconds:.6f} seconds")
        print(f"Saved model to: {model_path}")
        print(f"Sample predictions (first 10): {predictions[:10].tolist()}")
        print(f"Actual values      (first 10): {y_test.head(10).tolist()}")
        print(f"Reload check (first 3 preds):  {loaded_predictions.tolist()}")

    return {
        "results": results,
        "split": {
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
            "test_size": test_size,
            "random_state": random_state,
        },
    }


if __name__ == "__main__":
    summary = train_and_save_models(test_size=0.2, random_state=42)

    print("\n=== TRAINING SUMMARY ===")
    for name, info in summary["results"].items():
        print(
            f"{name}: trained in {info['train_time_seconds']:.6f}s, saved to {info['model_path']}"
        )

    print("\nSplit info:", summary["split"])

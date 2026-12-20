r"""
evaluate.py
-----------
Evaluates the trained occupancy classification models on the test split.

Metrics (calculated on real predictions):
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Run from project root:
    .\.venv\Scripts\python.exe src/evaluate.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data_loader import load_combined_dataset
from preprocessing import create_time_based_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}


def evaluate_models(test_size: float = 0.2) -> pd.DataFrame:
    """Load saved models, evaluate on the same time-based test split, and save results."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_combined_dataset()
    split = create_time_based_split(raw_df, test_size=test_size)
    X_test = split["X_test"]
    y_test = split["y_test"]

    rows = []
    confusion_matrices = {}

    for display_name, filename in MODEL_FILES.items():
        model_path = MODELS_DIR / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run src/train.py first.")

        model = joblib.load(model_path)
        y_pred = model.predict(X_test)

        # Metrics for the positive class (1 = Occupied)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        confusion_matrices[display_name] = cm

        rows.append(
            {
                "Model": display_name,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
                "TN": int(cm[0, 0]),
                "FP": int(cm[0, 1]),
                "FN": int(cm[1, 0]),
                "TP": int(cm[1, 1]),
            }
        )

        print(f"\n=== {display_name} ===")
        print(f"Accuracy : {accuracy:.6f}")
        print(f"Precision: {precision:.6f}")
        print(f"Recall   : {recall:.6f}")
        print(f"F1-score : {f1:.6f}")
        print("Confusion matrix (rows=actual [0,1], cols=predicted [0,1]):")
        print(cm)

    results_df = pd.DataFrame(rows)

    # Save metrics table.
    report_path = RESULTS_DIR / "evaluation_metrics.csv"
    results_df.to_csv(report_path, index=False)
    print(f"\nSaved evaluation metrics to: {report_path}")

    # Save confusion matrix charts.
    for display_name, cm in confusion_matrices.items():
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Predicted 0 (Unoccupied)", "Predicted 1 (Occupied)"],
            yticklabels=["Actual 0 (Unoccupied)", "Actual 1 (Occupied)"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix - {display_name}")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        plt.tight_layout()
        safe_name = display_name.lower().replace(" ", "_")
        out_path = CHARTS_DIR / f"confusion_matrix_{safe_name}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved confusion matrix chart to: {out_path}")

    # Print a nice comparison table.
    display_df = results_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-score"]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")
    print("\n=== MODEL COMPARISON TABLE ===")
    print(display_df.to_string(index=False))

    return results_df


if __name__ == "__main__":
    evaluate_models(test_size=0.2)

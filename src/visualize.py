r"""
visualize.py
------------
Generates and saves project charts to results/charts/.

Charts:
- Occupancy distribution
- Sensor feature distributions
- Model accuracy comparison
- Precision/Recall/F1 comparison
- Prediction latency comparison
- Confusion matrices (if evaluation has been run)

Run from project root:
    .\.venv\Scripts\python.exe src/visualize.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from data_loader import load_combined_dataset
from preprocessing import create_time_based_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
MODELS_DIR = PROJECT_ROOT / "models"


def save_occupancy_and_feature_charts() -> None:
    """Save dataset exploration charts."""
    df = load_combined_dataset()
    sns.set_theme(style="whitegrid")

    # Occupancy distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Occupancy"].value_counts().sort_index()
    ax.bar(["Unoccupied (0)", "Occupied (1)"], [counts.get(0, 0), counts.get(1, 0)], color=["#4C72B0", "#DD8452"])
    ax.set_title("Occupancy Distribution (Combined Dataset)")
    ax.set_ylabel("Number of Records")
    for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        ax.text(i, v + 100, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "occupancy_distribution.png", dpi=150)
    plt.close()

    # Feature distributions
    features = ["Temperature", "Humidity", "Light", "CO2"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.histplot(data=df, x=col, hue="Occupancy", bins=40, kde=True, ax=axes[i], palette={0: "#4C72B0", 1: "#DD8452"})
        axes[i].set_title(f"{col} Distribution by Occupancy")
    plt.suptitle("Sensor Feature Distributions by Occupancy", fontsize=14)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "feature_distributions.png", dpi=150)
    plt.close()


def save_model_comparison_charts() -> None:
    """Save model comparison charts from performance_report.csv."""
    report_path = RESULTS_DIR / "performance_report.csv"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}. Run evaluate.py and performance.py first.")

    df = pd.read_csv(report_path)
    sns.set_theme(style="whitegrid")

    # Accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["Model"], df["Accuracy"], color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.bar_label(bars, fmt="%.4f")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "model_accuracy_comparison.png", dpi=150)
    plt.close()

    # Precision/Recall/F1 comparison
    metric_df = df.melt(id_vars="Model", value_vars=["Precision", "Recall", "F1-score"], var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=metric_df, x="Model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Precision, Recall, and F1-score Comparison")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "model_metrics_comparison.png", dpi=150)
    plt.close()

    # Prediction latency comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["Model"], df["Avg Prediction Latency (s)"], color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_title("Average Prediction Latency Comparison (Lower is Better)")
    ax.set_ylabel("Avg Prediction Latency (seconds)")
    ax.bar_label(bars, fmt="%.6f")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "prediction_latency_comparison.png", dpi=150)
    plt.close()

    # Training time comparison (useful extra)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["Model"], df["Training Time (s)"], color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_title("Training Time Comparison")
    ax.set_ylabel("Training Time (seconds)")
    ax.bar_label(bars, fmt="%.4f")
    plt.xticks(rotation=10)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "training_time_comparison.png", dpi=150)
    plt.close()


def save_confusion_matrices() -> None:
    """Save confusion matrix charts from saved models."""
    raw_df = load_combined_dataset()
    split = create_time_based_split(raw_df, test_size=0.2)
    X_test, y_test = split["X_test"], split["y_test"]

    model_files = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "Random Forest": "random_forest.joblib",
    }

    for name, filename in model_files.items():
        path = MODELS_DIR / filename
        if not path.exists():
            continue
        model = joblib.load(path)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0 (Unoccupied)", "Pred 1 (Occupied)"],
            yticklabels=["Actual 0 (Unoccupied)", "Actual 1 (Occupied)"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix - {name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()
        out = CHARTS_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"Saved: {out}")


def generate_all_charts() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    save_occupancy_and_feature_charts()
    print("Saved occupancy and feature charts.")
    save_model_comparison_charts()
    print("Saved model comparison charts.")
    save_confusion_matrices()
    print(f"All charts saved to: {CHARTS_DIR}")


if __name__ == "__main__":
    generate_all_charts()

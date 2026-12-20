r"""
predict.py
----------
Loads the saved best occupancy model and predicts whether a room is
OCCUPIED or UNOCCUPIED from new sensor readings.

Inputs (features):
- Temperature
- Humidity
- Light
- CO2

Run from project root (example):
    .\.venv\Scripts\python.exe src/predict.py --temperature 23.18 --humidity 27.27 --light 426.0 --co2 721.25

Interactive mode:
    .\.venv\Scripts\python.exe src/predict.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_model.joblib"
FALLBACK_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"


def load_model(model_path: Path | None = None):
    """Load a saved model pipeline."""
    path = model_path or DEFAULT_MODEL_PATH
    if not path.exists():
        if FALLBACK_MODEL_PATH.exists():
            path = FALLBACK_MODEL_PATH
        else:
            raise FileNotFoundError(
                f"No saved model found at {DEFAULT_MODEL_PATH} or {FALLBACK_MODEL_PATH}. "
                "Run src/train.py first."
            )
    return joblib.load(path), path


def validate_readings(temperature: float, humidity: float, light: float, co2: float) -> None:
    """Basic input validation to catch obvious mistakes."""
    if humidity < 0 or humidity > 100:
        raise ValueError("Humidity should be between 0 and 100 (%).")
    if light < 0:
        raise ValueError("Light must be >= 0 (Lux).")
    if co2 < 0:
        raise ValueError("CO2 must be >= 0 (ppm).")
    # Temperature is allowed to be negative in theory, but room sensors usually aren't.
    # We don't hard-fail on temperature to keep the script flexible.


def predict_occupancy(temperature: float, humidity: float, light: float, co2: float, model_path: Path | None = None) -> dict:
    """Predict occupancy for one set of sensor readings."""
    validate_readings(temperature, humidity, light, co2)
    model, used_path = load_model(model_path)

    # Create a DataFrame with the same feature names used during training.
    input_df = pd.DataFrame(
        [[temperature, humidity, light, co2]],
        columns=FEATURE_COLUMNS,
    )

    prediction = int(model.predict(input_df)[0])

    result = {
        "temperature": temperature,
        "humidity": humidity,
        "light": light,
        "co2": co2,
        "prediction": prediction,
        "label": "Occupied" if prediction == 1 else "Unoccupied",
        "model_path": str(used_path),
    }

    # Add probability if the model supports it (Logistic Regression / Random Forest do).
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        result["probability_unoccupied"] = float(proba[classes.index(0)])
        result["probability_occupied"] = float(proba[classes.index(1)])

    return result


def print_result(result: dict) -> None:
    """Display prediction clearly."""
    print("\n=== Occupancy Prediction ===")
    print(f"Model used   : {result['model_path']}")
    print("Input readings:")
    print(f"  Temperature: {result['temperature']}")
    print(f"  Humidity   : {result['humidity']}")
    print(f"  Light      : {result['light']}")
    print(f"  CO2        : {result['co2']}")
    print(f"Prediction   : {result['prediction']} ({result['label']})")
    if "probability_occupied" in result:
        print(f"Confidence   : Occupied={result['probability_occupied']:.4f}, Unoccupied={result['probability_unoccupied']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict room occupancy from sensor readings.")
    parser.add_argument("--temperature", type=float, help="Temperature value")
    parser.add_argument("--humidity", type=float, help="Humidity value")
    parser.add_argument("--light", type=float, help="Light intensity value")
    parser.add_argument("--co2", type=float, help="CO2 concentration value")
    parser.add_argument("--model", type=str, default=None, help="Optional path to a saved .joblib model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model) if args.model else None

    # If CLI args are provided, use them. Otherwise run a sample + prompt.
    if all(v is not None for v in [args.temperature, args.humidity, args.light, args.co2]):
        result = predict_occupancy(args.temperature, args.humidity, args.light, args.co2, model_path=model_path)
        print_result(result)
        return

    print("No command-line sensor values provided. Running sample predictions...\n")

    samples = [
        {"temperature": 23.18, "humidity": 27.27, "light": 426.0, "co2": 721.25, "note": "bright room, higher CO2 (likely occupied)"},
        {"temperature": 20.0, "humidity": 23.0, "light": 0.0, "co2": 450.0, "note": "dark room, low CO2 (likely unoccupied)"},
    ]

    for sample in samples:
        note = sample.pop("note")
        print(f"Sample: {note}")
        result = predict_occupancy(**sample, model_path=model_path)
        print_result(result)

    # Optional interactive input.
    try:
        answer = input("\nDo you want to enter your own sensor readings? (y/n): ").strip().lower()
    except EOFError:
        answer = "n"

    if answer == "y":
        temperature = float(input("Temperature: ").strip())
        humidity = float(input("Humidity: ").strip())
        light = float(input("Light: ").strip())
        co2 = float(input("CO2: ").strip())
        result = predict_occupancy(temperature, humidity, light, co2, model_path=model_path)
        print_result(result)


if __name__ == "__main__":
    main()

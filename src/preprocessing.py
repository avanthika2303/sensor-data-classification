"""
preprocessing.py
----------------
Cleans the occupancy dataset and prepares it for machine learning.

Responsibilities:
- Define which columns are features (X) and which is the target (y)
- Clean data (missing values / duplicates)
- Provide reusable preprocessing pieces (including scaling for models that need it)

Important ML practice:
- Scaling should be fit on TRAINING data only (not on the full dataset).
  To prevent data leakage, we use scikit-learn Pipelines in the training stage.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# The project brief specifies these 4 sensor inputs.
FEATURE_COLUMNS = ["Temperature", "Humidity", "Light", "CO2"]

# Extra column present in the UCI dataset (derived from temperature/humidity).
# We keep it documented here, but do not use it by default.
OPTIONAL_EXTRA_FEATURE = "HumidityRatio"

TARGET_COLUMN = "Occupancy"
DATE_COLUMN = "date"


def clean_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Return a cleaned copy of the dataset.

    Cleaning steps:
    1. Work on a copy (so we don't modify the original DataFrame).
    2. Standardize expected column names (strip spaces if any).
    3. Handle missing values:
       - Numeric columns: fill with median (safe default)
       - Non-numeric columns: fill with mode (most common value)
       (The UCI Occupancy dataset has no missing values, but this makes the code robust.)
    4. Remove duplicate rows (optional).
    """
    cleaned = df.copy()

    # Normalize column names just in case (e.g., accidental spaces).
    cleaned.columns = [col.strip() for col in cleaned.columns]

    # Handle missing values.
    numeric_cols = cleaned.select_dtypes(include=["number"]).columns
    non_numeric_cols = [col for col in cleaned.columns if col not in numeric_cols]

    if len(numeric_cols) > 0:
        numeric_medians = cleaned[numeric_cols].median(numeric_only=True)
        cleaned[numeric_cols] = cleaned[numeric_cols].fillna(numeric_medians)

    for col in non_numeric_cols:
        if cleaned[col].isna().any():
            mode_values = cleaned[col].mode(dropna=True)
            fill_value = mode_values.iloc[0] if not mode_values.empty else "unknown"
            cleaned[col] = cleaned[col].fillna(fill_value)

    # Remove duplicate rows.
    if drop_duplicates:
        cleaned = cleaned.drop_duplicates()

    return cleaned


def validate_required_columns(df: pd.DataFrame, feature_columns: list[str] | None = None) -> None:
    """Raise a clear error if required columns are missing."""
    feature_columns = feature_columns or FEATURE_COLUMNS
    required = set(feature_columns + [TARGET_COLUMN])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def split_features_target(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into X (features) and y (target).

    Returns:
        X: DataFrame containing only the selected input features.
        y: Series containing the occupancy label (0/1).
    """
    feature_columns = feature_columns or FEATURE_COLUMNS
    validate_required_columns(df, feature_columns=feature_columns)

    X = df[feature_columns].copy()
    y = df[target_column].copy()
    return X, y


def build_numeric_preprocessor(feature_columns: list[str] | None = None, scale: bool = True) -> ColumnTransformer:
    """Build a preprocessing transformer for numeric sensor features.

    If scale=True, applies StandardScaler (recommended for Logistic Regression).
    If scale=False, passes numeric values through after imputation.

    We include an imputer inside the pipeline so the same preprocessing is applied
    consistently during training and prediction.
    """
    feature_columns = feature_columns or FEATURE_COLUMNS

    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        # StandardScaler makes features comparable (mean ~0, std ~1).
        steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=steps)

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_pipeline, feature_columns)],
        remainder="drop",  # drop columns not listed as features
    )
    return preprocessor


def prepare_dataframe_for_training(df: pd.DataFrame, feature_columns: list[str] | None = None) -> pd.DataFrame:
    """Clean and validate a raw dataframe for training/evaluation."""
    feature_columns = feature_columns or FEATURE_COLUMNS
    cleaned = clean_data(df, drop_duplicates=True)
    validate_required_columns(cleaned, feature_columns=feature_columns)

    # Ensure target is integer 0/1.
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    # Ensure features are numeric.
    for col in feature_columns:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise")

    return cleaned


def create_time_based_split(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.2,
) -> dict:
    """Create a time-aware train/test split.

    Why time-based instead of random split?
    - Sensor readings are recorded over time (about once per minute).
    - Randomly mixing rows would put very similar neighboring readings into both
      train and test sets, causing data leakage and overly optimistic scores.
    - A time-based split simulates a more realistic case: train on earlier data,
      test on later unseen data.

    Note on stratification:
    - Stratified random splitting is useful for i.i.d. data, but it would break
      time order here. We therefore do NOT stratify this time-based split.
    """
    feature_columns = feature_columns or FEATURE_COLUMNS
    if DATE_COLUMN not in df.columns:
        raise ValueError(f"Expected '{DATE_COLUMN}' column for time-based split.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    prepared = prepare_dataframe_for_training(df, feature_columns=feature_columns)
    prepared = prepared.copy()
    prepared[DATE_COLUMN] = pd.to_datetime(prepared[DATE_COLUMN], errors="raise")
    prepared = prepared.sort_values(DATE_COLUMN).reset_index(drop=True)

    split_index = int(len(prepared) * (1 - test_size))
    train_df = prepared.iloc[:split_index].copy()
    test_df = prepared.iloc[split_index:].copy()

    X_train, y_train = split_features_target(train_df, feature_columns, target_column)
    X_test, y_test = split_features_target(test_df, feature_columns, target_column)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_df": train_df,
        "test_df": test_df,
        "split_index": split_index,
    }


if __name__ == "__main__":
    # Quick demo using the real dataset files.
    from data_loader import load_combined_dataset

    raw = load_combined_dataset()
    print("Raw shape:", raw.shape)
    print("Raw missing values (total):", int(raw.isna().sum().sum()))
    print("Raw duplicates:", int(raw.duplicated().sum()))

    cleaned = prepare_dataframe_for_training(raw)
    print("\nCleaned shape:", cleaned.shape)
    print("Cleaned missing values (total):", int(cleaned.isna().sum().sum()))
    print("Cleaned duplicates:", int(cleaned.duplicated().sum()))

    X, y = split_features_target(cleaned)
    print("\nFeatures used (X columns):", list(X.columns))
    print("Target (y):", y.name)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Class distribution:\n", y.value_counts().to_string())

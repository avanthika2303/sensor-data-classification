"""
data_loader.py
--------------
Responsible for loading the UCI Occupancy Detection dataset files.

Dataset source (official):
https://archive.ics.uci.edu/dataset/357/occupancy+detection

The dataset contains three files:
- datatraining.txt  : training measurements
- datatest.txt      : test measurements
- datatest2.txt     : additional test measurements
"""

from pathlib import Path

import pandas as pd


# Project root is the parent of the "src" folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"


def load_occupancy_file(filename: str) -> pd.DataFrame:
    """Load one occupancy dataset file from the dataset/ directory.

    The UCI files are comma-separated text files with a header row.
    The first column is an index column (row number) in the original files.
    """
    file_path = DATASET_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}\n"
            "Make sure the UCI Occupancy Detection files are in the dataset/ folder."
        )

    # index_col=0 because the first column is just a row index from the source file.
    df = pd.read_csv(file_path, index_col=0)
    return df


def load_all_datasets() -> dict:
    """Load all three UCI occupancy dataset files.

    Returns a dictionary with keys: 'training', 'test', 'test2'.
    """
    return {
        "training": load_occupancy_file("datatraining.txt"),
        "test": load_occupancy_file("datatest.txt"),
        "test2": load_occupancy_file("datatest2.txt"),
    }


def load_combined_dataset() -> pd.DataFrame:
    """Load and combine all three files into one DataFrame.

    This is useful for exploration. The source of each row is stored in
    a 'source_file' column so we can still trace where it came from.
    """
    datasets = load_all_datasets()
    frames = []
    for name, df in datasets.items():
        temp = df.copy()
        temp["source_file"] = name
        frames.append(temp)

    combined = pd.concat(frames, ignore_index=True)
    return combined


if __name__ == "__main__":
    # Quick check when running this file directly.
    datasets = load_all_datasets()
    for name, df in datasets.items():
        print(f"\n=== {name} ===")
        print("Shape:", df.shape)
        print("Columns:", list(df.columns))

    combined = load_combined_dataset()
    print("\n=== combined ===")
    print("Shape:", combined.shape)
    print(combined.head())

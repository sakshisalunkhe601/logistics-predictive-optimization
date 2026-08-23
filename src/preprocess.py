"""
preprocess.py
-------------
Loads the raw logistics CSV, inspects/cleans it, and prepares
train/test splits ready for model training.

Each preprocessing step below includes a short explanation of *why*
it is needed - this matters for a beginner-friendly, explainable
data science project.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "distance_km",
    "shipment_volume",
    "number_of_stops",
    "fuel_cost",
    "delay_minutes",
    "route_type",  # will be one-hot encoded
]
TARGET_COLUMN = "delivery_time_min"


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load the logistics dataset from CSV.

    Why: We need the raw data in memory before we can inspect or
    clean it.
    """
    df = pd.read_csv(csv_path, parse_dates=["delivery_date"])
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Print basic diagnostics about the dataset.

    Why: Before modeling, we must understand the shape, data types,
    and data quality (missing values, duplicates) of the dataset -
    skipping this step risks training a model on flawed data.
    """
    print(f"[preprocess] Shape: {df.shape}")
    print("[preprocess] Data types:")
    print(df.dtypes)

    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"[preprocess] Missing values (total={total_missing}):")
    print(missing[missing > 0] if total_missing else "  None found.")

    duplicates = df.duplicated().sum()
    print(f"[preprocess] Duplicate records: {duplicates}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and duplicate rows.

    Why: Missing values can break scikit-learn models, and duplicate
    rows can bias the model by over-weighting repeated records.
    We use median imputation for numeric columns (robust to
    outliers) and drop exact duplicate rows.
    """
    df = df.copy()

    # Drop exact duplicate rows, if any
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"[preprocess] Dropped {before - after} duplicate rows.")

    # Impute missing numeric values with the column median (robust to outliers)
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"[preprocess] Filled missing values in '{col}' with median={median_val:.2f}")

    # Impute missing categorical values with the mode (most frequent category)
    categorical_cols = df.select_dtypes(include="object").columns
    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode().iloc[0]
            df[col] = df[col].fillna(mode_val)
            print(f"[preprocess] Filled missing values in '{col}' with mode='{mode_val}'")

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the route_type categorical column.

    Why: Machine learning models in scikit-learn require numeric
    input. One-hot encoding converts the categorical 'route_type'
    column into separate binary (0/1) columns without implying a
    false numeric order between categories (e.g. Urban=0, Rural=1
    would incorrectly imply Rural > Urban).
    """
    df = pd.get_dummies(df, columns=["route_type"], prefix="route", drop_first=False)
    return df


def build_feature_target(df_encoded: pd.DataFrame):
    """Separate features (X) and target (y).

    Why: Supervised ML models require the input features (X) and
    the value we want to predict (y) to be separated. We deliberately
    exclude 'shipment_id' (a unique identifier with no predictive
    value) and 'delivery_date' / 'transportation_cost' /
    'on_time_delivery' (not part of the requested feature set) from X.
    """
    route_dummy_cols = [c for c in df_encoded.columns if c.startswith("route_")]
    feature_cols = [
        "distance_km",
        "shipment_volume",
        "number_of_stops",
        "fuel_cost",
        "delay_minutes",
    ] + route_dummy_cols

    X = df_encoded[feature_cols]
    y = df_encoded[TARGET_COLUMN]
    return X, y, feature_cols


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Split data into train and test sets (80:20).

    Why: We must evaluate the model on data it has never seen during
    training to get an honest estimate of real-world performance.
    A fixed random_state makes the split reproducible.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def run_preprocessing(csv_path: Path):
    """Full preprocessing pipeline entry point used by main.py."""
    df_raw = load_data(csv_path)
    inspect_data(df_raw)
    df_clean = clean_data(df_raw)
    df_encoded = encode_categoricals(df_clean)
    X, y, feature_cols = build_feature_target(df_encoded)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"[preprocess] Train set: {X_train.shape}, Test set: {X_test.shape}")

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "df_encoded": df_encoded,
        "X": X,
        "y": y,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    csv_path = project_root / "data" / "logistics_data.csv"
    run_preprocessing(csv_path)

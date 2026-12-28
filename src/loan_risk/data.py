from pathlib import Path
import pandas as pd


def load_dataset(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Put your CSV in data/loan_data.csv or use --data.")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")
    return frame


def validate_target(frame, target):
    if target not in frame.columns:
        raise ValueError(f"Target '{target}' not found. Available columns: {list(frame.columns)}")
    y = frame[target]
    if y.isna().any():
        raise ValueError(f"Target '{target}' contains missing values.")
    if y.nunique() != 2:
        raise ValueError(f"Expected exactly two target classes; got {y.nunique()}.")
    return y


def identifier_columns(columns):
    return [c for c in columns if c.lower() in {"loan_id", "id", "customer_id", "application_id"}]

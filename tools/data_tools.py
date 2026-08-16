import pandas as pd
from pydantic import BaseModel
from typing import Literal


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    missing_pct: float
    unique_count: int


class DatasetProfile(BaseModel):
    n_rows: int
    n_columns: int
    columns: list[ColumnProfile]
    target_column: str
    target_unique_count: int
    problem_type: Literal["binary_classification", "multiclass_classification", "regression"]
    detection_confidence: Literal["high", "medium", "low"]
    detection_reasoning: str


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def inspect_dataset(df: pd.DataFrame) -> dict:
    return {
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "column_names": list(df.columns),
    }


def profile_dataset(df: pd.DataFrame) -> list[ColumnProfile]:
    profiles = []
    for col in df.columns:
        profiles.append(ColumnProfile(
            name=col,
            dtype=str(df[col].dtype),
            missing_pct=round(df[col].isna().mean() * 100, 2),
            unique_count=df[col].nunique(),
        ))
    return profiles


def detect_problem_type(df: pd.DataFrame, target_column: str) -> tuple[str, str, str]:
    target = df[target_column]
    n_unique = target.nunique()
    is_numeric = pd.api.types.is_numeric_dtype(target)

    if not is_numeric:
        if n_unique == 2:
            return "binary_classification", "high", f"Target '{target_column}' is non-numeric with exactly 2 unique values."
        return "multiclass_classification", "high", f"Target '{target_column}' is non-numeric with {n_unique} unique values."

    if n_unique == 2:
        return "binary_classification", "high", f"Target '{target_column}' is numeric but has only 2 unique values (0/1 style)."

    if n_unique <= 10:
        return "multiclass_classification", "medium", f"Target '{target_column}' is numeric with only {n_unique} unique values — could be multiclass or could be a discrete-but-continuous quantity. Worth human confirmation."

    return "regression", "high", f"Target '{target_column}' is numeric with {n_unique} unique values, consistent with a continuous target."
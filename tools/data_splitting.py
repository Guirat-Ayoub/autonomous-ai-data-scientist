import pandas as pd
from sklearn.model_selection import train_test_split
from configs.settings import settings


def split_dataset(df: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val_df, test_df = train_test_split(
        df,
        test_size=settings.test_size,
        random_state=settings.random_seed,
        stratify=df[target_column],
    )

    relative_val_size = settings.val_size / (1 - settings.test_size)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        random_state=settings.random_seed,
        stratify=train_val_df[target_column],
    )

    return train_df, val_df, test_df

def extract_features_and_target(df, target_column: str):
    X = df.drop(columns=[target_column])

    if pd.api.types.is_numeric_dtype(df[target_column]):
        y = df[target_column]
    else:
        y = df[target_column].map({"Yes": 1, "No": 0})

    return X, y
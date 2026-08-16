import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class FeatureEngineer:
    def __init__(self):
        self.numeric_columns: list[str] = []
        self.categorical_columns: list[str] = []
        self.scaler: StandardScaler | None = None
        self.encoder: OneHotEncoder | None = None
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, target_column: str) -> None:
        feature_df = df.drop(columns=[target_column])

        self.numeric_columns = feature_df.select_dtypes(include="number").columns.tolist()
        self.categorical_columns = feature_df.select_dtypes(exclude="number").columns.tolist()

        self.scaler = StandardScaler()
        self.scaler.fit(feature_df[self.numeric_columns].fillna(0))

        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder.fit(feature_df[self.categorical_columns].fillna("missing"))

        self._is_fitted = True

    def transform(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("FeatureEngineer.transform() called before fit(). Fit on training data first.")

        feature_df = df.drop(columns=[target_column])

        numeric_scaled = self.scaler.transform(feature_df[self.numeric_columns].fillna(0))
        numeric_df = pd.DataFrame(numeric_scaled, columns=self.numeric_columns, index=df.index)

        categorical_encoded = self.encoder.transform(feature_df[self.categorical_columns].fillna("missing"))
        encoded_columns = self.encoder.get_feature_names_out(self.categorical_columns)
        categorical_df = pd.DataFrame(categorical_encoded, columns=encoded_columns, index=df.index)

        result = pd.concat([numeric_df, categorical_df], axis=1)
        result[target_column] = df[target_column].values
        return result
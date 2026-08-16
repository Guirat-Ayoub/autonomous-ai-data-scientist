import shap
import pandas as pd
from schemas.explanation import FeatureContribution, ExplanationResult


def compute_shap_values(model, X_sample: pd.DataFrame):
    explainer = shap.Explainer(model, X_sample, model_output="probability")
    shap_values = explainer(X_sample)
    return shap_values


def explain_single_prediction(model, X_sample: pd.DataFrame, row_index: int, top_n: int = 5) -> ExplanationResult:
    shap_values = compute_shap_values(model, X_sample)

    row_values = shap_values[row_index].values
    feature_names = X_sample.columns.tolist()

    contributions = [
        FeatureContribution(feature=name, shap_value=float(val))
        for name, val in zip(feature_names, row_values)
    ]

    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
    top_contributions = contributions[:top_n]

    base_value = float(shap_values[row_index].base_values)
    predicted_value = base_value + sum(c.shap_value for c in contributions)

    return ExplanationResult(
        row_index=row_index,
        base_value=base_value,
        predicted_value=predicted_value,
        top_contributions=top_contributions,
    )
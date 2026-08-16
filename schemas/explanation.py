from pydantic import BaseModel


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float


class ExplanationResult(BaseModel):
    row_index: int
    base_value: float
    predicted_value: float
    top_contributions: list[FeatureContribution]
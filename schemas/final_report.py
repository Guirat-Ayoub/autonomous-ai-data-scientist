from pydantic import BaseModel


class FinalReport(BaseModel):
    problem_type: str
    best_model: str
    best_model_metrics: dict[str, float]
    key_features: list[str]
    explanation_summary: str
    explanation_limitations: str
    research_findings: str
    recommended_actions: list[str]
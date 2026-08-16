from pydantic import BaseModel
from typing import Optional


class EvaluationResult(BaseModel):
    model_key: str
    problem_type: str
    metrics: dict[str, float]
    confusion_matrix: Optional[list[list[int]]] = None
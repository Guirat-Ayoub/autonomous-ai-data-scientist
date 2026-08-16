from typing import Optional
from typing_extensions import TypedDict


class PipelineState(TypedDict, total=False):
    csv_path: str
    target_column: str

    dataset_profile: Optional[dict]
    ml_results: Optional[dict]
    evaluation: Optional[dict]
    explanation: Optional[dict]
    research_findings: Optional[dict]
    final_report: Optional[dict]

    supervisor_history: list[str]
    _next: str
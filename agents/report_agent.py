from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from schemas.final_report import FinalReport

model = init_chat_model(model="gemini-3.1-flash-lite", model_provider="google_genai")

SYSTEM_PROMPT = """
You are the Report Agent in an autonomous data science pipeline.

Synthesize all provided results into a final report. In recommended_actions,
suggest concrete, business-relevant next steps based on the actual metrics
and explanations provided — not generic advice. Ground every claim in the
specific numbers and findings given to you; do not introduce new claims.
"""


def report_agent(
    problem_type: str,
    best_model_key: str,
    metrics: dict,
    top_features: list[str],
    explanation_summary: str,
    explanation_limitations: str,
    research_answer: str,
) -> FinalReport:
    structured_model = model.with_structured_output(FinalReport)

    result = structured_model.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Problem type: {problem_type}\n"
            f"Best model: {best_model_key}\n"
            f"Metrics: {metrics}\n"
            f"Top features from SHAP: {top_features}\n"
            f"Explanation summary: {explanation_summary}\n"
            f"Explanation limitations: {explanation_limitations}\n"
            f"Research findings: {research_answer}"
        )),
    ])

    return result
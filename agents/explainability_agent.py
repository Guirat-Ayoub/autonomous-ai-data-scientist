from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from schemas.explanation import ExplanationResult
from pydantic import BaseModel

model = init_chat_model(model="gemini-3.1-flash-lite", model_provider="google_genai")

SYSTEM_PROMPT = """
You are the Explainability Agent in an autonomous data science pipeline.

You are given SHAP feature contributions for one specific model prediction.
Write a clear, business-stakeholder-friendly explanation of why the model
made this prediction, referencing the actual feature names and their
contribution direction (increased or decreased predicted risk).

You MUST include an explicit limitations statement: SHAP values reflect
correlational patterns the model learned from historical data, not proven
causal relationships. A high contribution from a feature does not mean
changing that feature would change the outcome. Do not imply causation
anywhere in your explanation.
"""


class ExplanationSummary(BaseModel):
    summary: str
    limitations: str


def explainability_agent(explanation: ExplanationResult) -> ExplanationSummary:
    structured_model = model.with_structured_output(ExplanationSummary)

    contributions_text = "\n".join(
        f"- {c.feature}: {'+' if c.shap_value > 0 else ''}{c.shap_value:.4f}"
        for c in explanation.top_contributions
    )

    result = structured_model.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Base value (average prediction): {explanation.base_value:.4f}\n"
            f"This prediction: {explanation.predicted_value:.4f}\n"
            f"Top contributing features:\n{contributions_text}"
        )),
    ])

    return result
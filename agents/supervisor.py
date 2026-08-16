from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from pydantic import BaseModel
from typing import Literal
from state import PipelineState

model = init_chat_model(model="gemini-3.1-flash-lite", model_provider="google_genai")

SYSTEM_PROMPT = """
You are the Supervisor Agent in an autonomous data science pipeline.

Given the current state (what has and hasn't been computed yet), decide
which agent should run next, or whether enough information exists to
produce the final report.

Rules:
- data_analysis must run before anything else.
- ml_training must run before evaluation, explainability, or the report.
- evaluation must run before the report.
- explainability should run before the report if a model exists.
- research is OPTIONAL — only call it if it would meaningfully strengthen
  the final report; do not call it just because it's available.
- Once ml_training, evaluation, and explainability are all done, prefer
  finishing (finalize) unless you have a specific reason more research
  would materially improve the report.
"""


class SupervisorDecision(BaseModel):
    next_agent: Literal["data_analysis", "ml_training", "evaluation", "explainability", "research", "finalize"]
    reasoning: str


def supervisor_node(state: PipelineState) -> dict:
    structured_model = model.with_structured_output(SupervisorDecision)

    state_summary = (
        f"dataset_profile: {'done' if state.get('dataset_profile') else 'not done'}\n"
        f"ml_results: {'done' if state.get('ml_results') else 'not done'}\n"
        f"evaluation: {'done' if state.get('evaluation') else 'not done'}\n"
        f"explanation: {'done' if state.get('explanation') else 'not done'}\n"
        f"research_findings: {'done' if state.get('research_findings') else 'not done'}\n"
        f"final_report: {'done' if state.get('final_report') else 'not done'}"
    )

    decision = structured_model.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Current state:\n{state_summary}"),
    ])

    history = state.get("supervisor_history", [])
    history = history + [f"{decision.next_agent}: {decision.reasoning}"]

    return {"_next": decision.next_agent, "supervisor_history": history}
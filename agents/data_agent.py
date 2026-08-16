from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from tools.data_tools import (
    load_dataset,
    inspect_dataset,
    profile_dataset,
    detect_problem_type,
    DatasetProfile,
)

model = init_chat_model(model="gemini-3.1-flash-lite", model_provider="google_genai")

SYSTEM_PROMPT = """
You are the Data Agent in an autonomous data science pipeline.

You are given already-computed, deterministic facts about a dataset:
row/column counts, per-column statistics, and a rule-based problem-type
detection with its confidence level and reasoning.

Your job is NOT to recompute or second-guess these facts. Your job is to
produce a final DatasetProfile that incorporates them, and to add any
additional caveats a data scientist would notice from the column profiles
(e.g. high missingness in an important column, suspiciously low unique
counts, potential data quality issues) that the deterministic checks
didn't explicitly flag.
"""


def data_agent(csv_path: str, target_column: str) -> DatasetProfile:
    df = load_dataset(csv_path)
    basic_info = inspect_dataset(df)
    column_profiles = profile_dataset(df)
    problem_type, confidence, reasoning = detect_problem_type(df, target_column)

    structured_model = model.with_structured_output(DatasetProfile)

    result = structured_model.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Basic info: {basic_info}\n"
            f"Column profiles: {[c.model_dump() for c in column_profiles]}\n"
            f"Target column: {target_column}\n"
            f"Detected problem type: {problem_type} (confidence: {confidence})\n"
            f"Detection reasoning: {reasoning}"
        )),
    ])

    return result
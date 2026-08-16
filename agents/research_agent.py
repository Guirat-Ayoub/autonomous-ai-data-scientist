from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage
from rag.ingestion import vector_store
from pydantic import BaseModel

model = init_chat_model(model="gemini-3.1-flash-lite", model_provider="google_genai")

SYSTEM_PROMPT = """
You are the Research Agent in an autonomous data science pipeline.

Answer the question using ONLY the provided source excerpts. For every
claim, cite which source excerpt it came from. If the excerpts don't
contain enough information to answer confidently, say so explicitly
rather than filling gaps with your own general knowledge.
"""


class ResearchAnswer(BaseModel):
    answer: str
    sources_used: list[str]
    confidence: str


def research_agent(question: str, k: int = 3) -> ResearchAnswer:
    results = vector_store.similarity_search(question, k=k)
    context = "\n\n".join(f"[Source {i+1}]: {doc.page_content}" for i, doc in enumerate(results))

    structured_model = model.with_structured_output(ResearchAnswer)

    result = structured_model.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Question: {question}\n\nSource excerpts:\n{context}"),
    ])

    return result
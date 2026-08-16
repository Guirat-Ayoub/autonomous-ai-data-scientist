from langgraph.graph import StateGraph, START, END
from state import PipelineState
from agents.supervisor import supervisor_node
from agents.pipeline_nodes import (
    data_analysis_node,
    ml_training_node,
    evaluation_node,
    explainability_node,
    research_node,
)

builder = StateGraph(PipelineState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("data_analysis", data_analysis_node)
builder.add_node("ml_training", ml_training_node)
builder.add_node("evaluation", evaluation_node)
builder.add_node("explainability", explainability_node)
builder.add_node("research", research_node)


def route_from_supervisor(state: PipelineState) -> str:
    return state["_next"]


routing_map = {
    "data_analysis": "data_analysis",
    "ml_training": "ml_training",
    "evaluation": "evaluation",
    "explainability": "explainability",
    "research": "research",
    "finalize": END,
}

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route_from_supervisor, routing_map)

for node_name in ["data_analysis", "ml_training", "evaluation", "explainability", "research"]:
    builder.add_edge(node_name, "supervisor")

graph = builder.compile()
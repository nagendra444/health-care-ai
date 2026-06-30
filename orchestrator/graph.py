from langgraph.graph import StateGraph, START, END
from agents.screening_agent import screening_node
from orchestrator.state import GraphState

def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("screening", screening_node)
    graph.add_edge(START, "screening")
    graph.add_edge("screening", END)
    return graph.compile()
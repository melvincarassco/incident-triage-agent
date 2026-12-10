"""Compiled LangGraph workflow builder for the incident triage agent."""

import os

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from incident_triage_agent.nodes import (
    human_approval_node,
    make_investigate_node,
    make_summarize_node,
    make_triage_node,
    route_after_investigate,
    route_after_triage,
)
from incident_triage_agent.state import IncidentState
from incident_triage_agent.tools import ALL_TOOLS, INVESTIGATION_TOOLS


def build_default_llm() -> ChatOllama:
    """Instantiate the default local Ollama chat model."""
    model = os.getenv("OLLAMA_MODEL", "qwen3")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model=model, base_url=base_url, temperature=0)


def build_incident_graph(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Build and compile the incident triage StateGraph.

    Args:
        llm: Chat model to use (defaults to local Ollama via `build_default_llm`).
        checkpointer: Checkpoint saver for thread persistence and HITL interrupts
            (defaults to `MemorySaver`).
    """
    model = llm or build_default_llm()
    saver = checkpointer or MemorySaver()

    graph = StateGraph(IncidentState)

    graph.add_node("triage", make_triage_node(model))
    graph.add_node("investigate", make_investigate_node(model))
    graph.add_node("tools", ToolNode(INVESTIGATION_TOOLS))
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("high_risk_tools", ToolNode(ALL_TOOLS))
    graph.add_node("summarize", make_summarize_node(model))

    graph.add_edge(START, "triage")
    graph.add_conditional_edges(
        "triage",
        route_after_triage,
        {"investigate": "investigate", "summarize": "summarize"},
    )
    graph.add_conditional_edges(
        "investigate",
        route_after_investigate,
        {
            "tools": "tools",
            "human_approval": "human_approval",
            "summarize": "summarize",
        },
    )
    graph.add_edge("tools", "investigate")
    graph.add_edge("high_risk_tools", "investigate")
    graph.add_edge("summarize", END)

    return graph.compile(checkpointer=saver)

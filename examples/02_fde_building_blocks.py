"""Lesson 2: FDE Building Blocks — Bounded Loop + Checkpointed Memory + Structured Output.

Run with:
    uv run python examples/02_fde_building_blocks.py
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

MAX_STEPS = 3


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    intent: str


class IntentClassification(BaseModel):
    """Deterministic entry gate: classify before letting the agent loop."""

    intent: Literal["status_check", "general_question"] = Field(
        description="status_check if asking about a service's health/metrics; otherwise general_question."
    )


@tool
def get_service_status(service: str) -> str:
    """Check whether a backend service is healthy or degraded."""
    statuses = {
        "payments-api": "DEGRADED (p99=2450ms, 18% errors)",
        "auth-service": "HEALTHY (p99=42ms, 0.1% errors)",
    }
    return statuses.get(service.lower(), f"Unknown service '{service}'")


base_llm = ChatOllama(model="qwen3", temperature=0)
classifier_llm = base_llm.with_structured_output(IntentClassification)
agent_llm = base_llm.bind_tools([get_service_status])


def classify_node(state: AgentState) -> dict:
    """Building Block 1: Prompting & Structured Output."""
    result = classifier_llm.invoke(
        [
            SystemMessage(content="Classify the user's latest request."),
            state["messages"][-1],
        ]
    )
    return {"intent": result.intent}


def agent_node(state: AgentState) -> dict:
    """Building Block 4: Bounded ReAct step."""
    response = agent_llm.invoke(state["messages"])
    return {"messages": [response], "steps": state.get("steps", 0) + 1}


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    """Deterministic scaffolding around a non-deterministic LLM."""
    if state.get("steps", 0) >= MAX_STEPS:
        return END
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return END


builder = StateGraph(AgentState)
builder.add_node("classify", classify_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode([get_service_status]))

builder.add_edge(START, "classify")
builder.add_edge("classify", "agent")
builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "__end__": END})
builder.add_edge("tools", "agent")

# MemorySaver persists state across turns for a given thread_id.
app = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "fde-session-1"}}

    print("--- Turn 1 ---")
    turn1 = app.invoke(
        {"messages": [HumanMessage(content="Is payments-api healthy?")], "steps": 0},
        config=config,
    )
    print(f"Intent: {turn1['intent']} | Steps: {turn1['steps']}")
    print(turn1["messages"][-1].content)

    print("\n--- Turn 2 (Follow-up using checkpointed memory) ---")
    turn2 = app.invoke(
        {"messages": [HumanMessage(content="What about auth-service?")], "steps": 0},
        config=config,
    )
    print(f"Intent: {turn2['intent']} | Steps: {turn2['steps']}")
    print(turn2["messages"][-1].content)

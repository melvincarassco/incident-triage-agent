"""Lesson 1: The simplest possible LangGraph agent (2 nodes + 1 conditional edge).

Run with:
    uv run python examples/01_easy_agent.py
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# 1. STATE: What the agent remembers as it moves between nodes.
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# 2. TOOL: A Python function the LLM can choose to call.
@tool
def get_service_status(service: str) -> str:
    """Check whether a backend service is healthy or degraded."""
    statuses = {
        "payments-api": "DEGRADED (p99=2450ms, 18% errors)",
        "auth-service": "HEALTHY (p99=42ms, 0.1% errors)",
    }
    return statuses.get(service.lower(), f"Unknown service '{service}'")


# 3. MODEL: Bind tools so the LLM knows their schemas.
llm = ChatOllama(model="qwen3", temperature=0).bind_tools([get_service_status])


# 4. NODE: Calls the LLM with the current message history.
def agent_node(state: AgentState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# 5. GRAPH: Wire nodes + edges into a loop.
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode([get_service_status]))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
builder.add_edge("tools", "agent")

app = builder.compile()


if __name__ == "__main__":
    result = app.invoke(
        {"messages": [HumanMessage(content="Is payments-api healthy right now?")]}
    )
    print(result["messages"][-1].content)

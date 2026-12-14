"""Lesson 3: FDE Production Guardrails — Policy Check, Idempotency & Risk-Tiered HITL.

Run with:
    uv run python examples/03_refund_guardrails.py
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

AUTO_APPROVE_LIMIT_USD = 50.0
MAX_REFUND_WINDOW_DAYS = 30

# Simulated order database + idempotency ledger
ORDERS = {
    "ORD-101": {"amount": 29.0, "days_since_delivery": 5, "refunded": False},
    "ORD-202": {"amount": 180.0, "days_since_delivery": 10, "refunded": False},
    "ORD-303": {"amount": 40.0, "days_since_delivery": 45, "refunded": False},
}


class RefundState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int


@tool
def lookup_order(order_id: str) -> str:
    """Look up order amount, delivery age in days, and refund status."""
    order = ORDERS.get(order_id.upper())
    if not order:
        return f"Order '{order_id}' not found."
    return (
        f"Order {order_id.upper()}: amount=${order['amount']}, "
        f"days_since_delivery={order['days_since_delivery']}, refunded={order['refunded']}"
    )


@tool
def refund_order(order_id: str, amount: float) -> str:
    """Issue a refund for an eligible order. Enforces policy and idempotency."""
    key = order_id.upper()
    order = ORDERS.get(key)
    if not order:
        return f"REJECTED: Order '{key}' not found."
    if order["refunded"]:
        return f"IDEMPOTENT_SKIP: Order '{key}' was already refunded."
    if order["days_since_delivery"] > MAX_REFUND_WINDOW_DAYS:
        return f"POLICY_DENIED: Order '{key}' is {order['days_since_delivery']}d old (limit {MAX_REFUND_WINDOW_DAYS}d)."
    if amount > order["amount"]:
        return f"POLICY_DENIED: Requested ${amount} exceeds order total ${order['amount']}."

    order["refunded"] = True
    return f"REFUND_ISSUED: ${amount:.2f} refunded for {key}."


TOOLS = [lookup_order, refund_order]
llm = ChatOllama(model="qwen3", temperature=0).bind_tools(TOOLS)


def agent_node(state: RefundState) -> dict:
    system = SystemMessage(
        content=(
            "You are an e-commerce support agent. Always call lookup_order first before "
            "calling refund_order. Follow company refund policy strictly."
        )
    )
    response = llm.invoke([system, *state["messages"]])
    return {"messages": [response], "steps": state.get("steps", 0) + 1}


def hitl_gate_node(state: RefundState) -> Command[Literal["tools", "agent"]]:
    """Pause for human approval ONLY when refund_order exceeds AUTO_APPROVE_LIMIT_USD."""
    last_msg = state["messages"][-1]
    for tc in getattr(last_msg, "tool_calls", []):
        if tc["name"] == "refund_order" and float(tc["args"].get("amount", 0)) > AUTO_APPROVE_LIMIT_USD:
            decision = interrupt(
                {
                    "question": f"Approve high-value refund > ${AUTO_APPROVE_LIMIT_USD}?",
                    "args": tc["args"],
                }
            )
            if not (decision.get("approved") if isinstance(decision, dict) else decision):
                denials = [
                    ToolMessage(
                        tool_call_id=c["id"],
                        content="DENIED by human supervisor: high-value refund rejected.",
                    )
                    for c in last_msg.tool_calls
                ]
                return Command(update={"messages": denials}, goto="agent")
    return Command(goto="tools")


def route_after_agent(state: RefundState) -> Literal["hitl_gate", "__end__"]:
    if state.get("steps", 0) >= 5:
        return END
    if getattr(state["messages"][-1], "tool_calls", None):
        return "hitl_gate"
    return END


builder = StateGraph(RefundState)
builder.add_node("agent", agent_node)
builder.add_node("hitl_gate", hitl_gate_node)
builder.add_node("tools", ToolNode(TOOLS))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent, {"hitl_gate": "hitl_gate", "__end__": END})
builder.add_edge("tools", "agent")

app = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "refund-demo-1"}}
    res = app.invoke(
        {"messages": [HumanMessage(content="Please refund ORD-202 for $180.")], "steps": 0},
        config=cfg,
    )
    while "__interrupt__" in res:
        payload = res["__interrupt__"][0].value
        print("[HITL]", payload)
        ok = input("Approve? [y/N]: ").strip().lower() in {"y", "yes"}
        res = app.invoke(Command(resume={"approved": ok}), config=cfg)
    print("\nFinal:", res["messages"][-1].content)

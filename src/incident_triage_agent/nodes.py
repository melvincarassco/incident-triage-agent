"""Graph nodes and routing logic for the incident triage agent."""

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.types import Command, interrupt

from incident_triage_agent.models import TriageDecision
from incident_triage_agent.state import IncidentState
from incident_triage_agent.tools import ALL_TOOLS

MAX_INVESTIGATION_STEPS = 5

TRIAGE_SYSTEM_PROMPT = (
    "You are an enterprise SRE incident triage classifier. "
    "Analyze the user's report and return a structured TriageDecision. "
    "Set needs_investigation=True for any outage, latency, auth, or database issue."
)

INVESTIGATE_SYSTEM_PROMPT = (
    "You are an enterprise SRE incident investigation agent. "
    "Use the available tools to check service health, fetch recent logs, and consult runbooks. "
    "Only call restart_service if telemetry and the runbook clearly justify a restart. "
    "Once you have enough evidence, stop calling tools and summarize your findings."
)

SUMMARIZE_SYSTEM_PROMPT = (
    "You are an enterprise SRE incident commander. "
    "Write a concise, actionable incident report covering: "
    "1) Severity & Service, 2) Root Cause / Evidence, 3) Actions Taken or Recommended."
)


def make_triage_node(llm: BaseChatModel):
    """Create the initial structured triage node."""
    structured_llm = llm.with_structured_output(TriageDecision)

    def triage_node(state: IncidentState) -> dict[str, Any]:
        messages = [SystemMessage(content=TRIAGE_SYSTEM_PROMPT), *state["messages"]]
        decision = structured_llm.invoke(messages)
        return {
            "triage": decision,
            "investigation_steps": state.get("investigation_steps", 0),
        }

    return triage_node


def make_investigate_node(llm: BaseChatModel):
    """Create the tool-calling investigation node."""
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def investigate_node(state: IncidentState) -> dict[str, Any]:
        triage = state.get("triage")
        triage_context = (
            f"Triage: severity={triage.severity}, service={triage.service}, "
            f"category={triage.category}, summary={triage.summary}"
            if triage
            else "Triage: unavailable"
        )
        messages = [
            SystemMessage(content=f"{INVESTIGATE_SYSTEM_PROMPT}\n{triage_context}"),
            *state["messages"],
        ]
        response = llm_with_tools.invoke(messages)
        return {
            "messages": [response],
            "investigation_steps": state.get("investigation_steps", 0) + 1,
        }

    return investigate_node


def human_approval_node(state: IncidentState) -> Command[Literal["high_risk_tools", "investigate"]]:
    """Pause execution before high-risk remediation and wait for human approval."""
    last_message = state["messages"][-1]
    pending_restarts = [
        tc for tc in getattr(last_message, "tool_calls", []) if tc["name"] == "restart_service"
    ]

    decision = interrupt(
        {
            "question": "Approve high-risk remediation action?",
            "actions": [
                {"tool": tc["name"], "args": tc["args"]} for tc in pending_restarts
            ],
        }
    )

    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)

    if approved:
        return Command(
            update={"approved_remediation": True},
            goto="high_risk_tools",
        )

    # Every tool_call on the last AIMessage must receive a matching ToolMessage
    # so the conversation history stays valid for subsequent LLM invocations.
    rejection_messages = [
        ToolMessage(
            tool_call_id=tc["id"],
            content=(
                f"DENIED by human operator: restart_service({tc['args']}) was not approved. "
                "Do not retry restart_service; summarize findings and recommend manual escalation."
            ),
        )
        for tc in getattr(last_message, "tool_calls", [])
    ]
    return Command(
        update={"approved_remediation": False, "messages": rejection_messages},
        goto="investigate",
    )


def make_summarize_node(llm: BaseChatModel):
    """Create the final report generation node."""

    def summarize_node(state: IncidentState) -> dict[str, Any]:
        triage = state.get("triage")
        triage_header = (
            f"Triage -> {triage.severity} | {triage.service} | {triage.category}"
            if triage
            else "Triage -> N/A"
        )
        history = list(state["messages"])
        # If the investigation loop hit MAX_INVESTIGATION_STEPS on a pending tool_call,
        # close out each unanswered tool_call so strict chat APIs accept the history.
        if history and getattr(history[-1], "tool_calls", None):
            for tc in history[-1].tool_calls:
                history.append(
                    ToolMessage(
                        tool_call_id=tc["id"],
                        content="Investigation step limit reached; summarize available evidence.",
                    )
                )
        messages = [
            SystemMessage(content=f"{SUMMARIZE_SYSTEM_PROMPT}\n{triage_header}"),
            *history,
        ]
        response = llm.invoke(messages)
        content = response.content if isinstance(response, AIMessage) else str(response)
        return {
            "messages": [response],
            "final_report": content,
        }

    return summarize_node


def route_after_triage(state: IncidentState) -> Literal["investigate", "summarize"]:
    """Skip tool-calling for simple questions that do not need investigation."""
    triage = state.get("triage")
    if triage and triage.needs_investigation:
        return "investigate"
    return "summarize"


def route_after_investigate(
    state: IncidentState,
) -> Literal["tools", "human_approval", "summarize"]:
    """Route to investigation tools, HITL approval, or final summary with loop bounds."""
    if state.get("investigation_steps", 0) >= MAX_INVESTIGATION_STEPS:
        return "summarize"

    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []
    if not tool_calls:
        return "summarize"

    if any(tc["name"] == "restart_service" for tc in tool_calls):
        return "human_approval"

    return "tools"

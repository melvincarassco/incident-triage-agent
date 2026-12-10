"""LangGraph state definition for the incident triage agent."""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from incident_triage_agent.models import TriageDecision


class IncidentState(TypedDict):
    """Shared state passed between all nodes in the LangGraph workflow.

    Attributes:
        messages: Conversation and tool-call history, merged via `add_messages`.
        triage: Structured triage classification produced by the triage node.
        investigation_steps: Bounded counter to prevent infinite tool-calling loops.
        approved_remediation: Human-in-the-loop decision for high-risk actions.
        final_report: Final incident summary returned to the operator.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    triage: TriageDecision | None
    investigation_steps: int
    approved_remediation: bool | None
    final_report: str | None

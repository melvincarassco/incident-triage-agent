"""Deterministic tests for tools, routing, bounded loops, and HITL interrupts."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command

from incident_triage_agent.graph import build_incident_graph
from incident_triage_agent.models import TriageDecision
from incident_triage_agent.tools import (
    check_service_health,
    fetch_recent_logs,
    restart_service,
    search_runbook,
)


class ScriptedChatModel(BaseChatModel):
    """Minimal fake chat model that replays scripted AIMessages and TriageDecisions."""

    responses: list[AIMessage]
    triage_decision: TriageDecision
    _cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        decision = self.triage_decision

        class _StructuredRunnable:
            def invoke(self, _messages: Any) -> TriageDecision:
                return decision

        return _StructuredRunnable()

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._cursor < len(self.responses):
            msg = self.responses[self._cursor]
            self._cursor += 1
        else:
            msg = AIMessage(content="Fallback summary report.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_tools_return_expected_telemetry() -> None:
    health = check_service_health.invoke({"service": "payments-api"})
    assert "degraded" in health
    assert "18.4%" in health

    logs = fetch_recent_logs.invoke({"service": "search-index", "limit": 2})
    assert "OOMKilled" in logs

    runbook = search_runbook.invoke({"category": "outage", "service": "search-index"})
    assert "human approval" in runbook.lower()

    restarted = restart_service.invoke({"service": "search-index", "reason": "OOMKilled"})
    assert "ACTION EXECUTED" in restarted


def test_simple_question_skips_investigation() -> None:
    llm = ScriptedChatModel(
        triage_decision=TriageDecision(
            severity="P4",
            service="unknown",
            category="question",
            needs_investigation=False,
            summary="User asked a general question.",
        ),
        responses=[AIMessage(content="Here is the general answer.")],
    )
    app = build_incident_graph(llm=llm)
    result = app.invoke(
        {"messages": [HumanMessage(content="What does P1 mean?")], "investigation_steps": 0},
        config={"configurable": {"thread_id": "t-simple"}},
    )

    assert result["investigation_steps"] == 0
    assert result["final_report"] == "Here is the general answer."


def test_hitl_approval_executes_restart_and_completes() -> None:
    llm = ScriptedChatModel(
        triage_decision=TriageDecision(
            severity="P1",
            service="search-index",
            category="outage",
            needs_investigation=True,
            summary="search-index is down.",
        ),
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "check_service_health",
                        "args": {"service": "search-index"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "restart_service",
                        "args": {"service": "search-index", "reason": "down 100% errors"},
                    }
                ],
            ),
            AIMessage(content="Restart approved and executed; search-index recovering."),
            AIMessage(content="P1 Report: search-index restarted after human approval."),
        ],
    )
    app = build_incident_graph(llm=llm)
    config = {"configurable": {"thread_id": "t-hitl-approve"}}

    paused = app.invoke(
        {"messages": [HumanMessage(content="search-index is down!")], "investigation_steps": 0},
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["actions"][0]["tool"] == "restart_service"

    resumed = app.invoke(Command(resume={"approved": True}), config=config)
    assert "__interrupt__" not in resumed
    assert resumed["approved_remediation"] is True
    assert "ACTION EXECUTED" in str([m.content for m in resumed["messages"]])
    assert "restarted" in resumed["final_report"].lower()


def test_hitl_rejection_blocks_restart_and_summarizes() -> None:
    llm = ScriptedChatModel(
        triage_decision=TriageDecision(
            severity="P2",
            service="payments-api",
            category="latency",
            needs_investigation=True,
            summary="payments-api latency spike.",
        ),
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_r1",
                        "name": "restart_service",
                        "args": {"service": "payments-api", "reason": "high latency"},
                    }
                ],
            ),
            AIMessage(content="Restart was denied; escalating to DBA team."),
            AIMessage(content="P2 Report: Restart denied by operator; escalated to DBA."),
        ],
    )
    app = build_incident_graph(llm=llm)
    config = {"configurable": {"thread_id": "t-hitl-reject"}}

    paused = app.invoke(
        {"messages": [HumanMessage(content="payments-api is slow")], "investigation_steps": 0},
        config=config,
    )
    assert "__interrupt__" in paused

    resumed = app.invoke(Command(resume={"approved": False}), config=config)
    assert resumed["approved_remediation"] is False
    assert "ACTION EXECUTED" not in str([m.content for m in resumed["messages"]])
    assert "denied" in resumed["final_report"].lower()


def test_bounded_loop_stops_after_max_steps() -> None:
    tool_calls = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"call_loop_{i}",
                    "name": "check_service_health",
                    "args": {"service": "payments-api"},
                }
            ],
        )
        for i in range(5)
    ]
    llm = ScriptedChatModel(
        triage_decision=TriageDecision(
            severity="P2",
            service="payments-api",
            category="latency",
            needs_investigation=True,
            summary="Loop test.",
        ),
        responses=tool_calls + [AIMessage(content="Bounded summary.")],
    )
    app = build_incident_graph(llm=llm)
    result = app.invoke(
        {"messages": [HumanMessage(content="payments-api slow")], "investigation_steps": 0},
        config={"configurable": {"thread_id": "t-loop"}},
    )

    assert result["investigation_steps"] == 5
    assert result["final_report"] == "Bounded summary."

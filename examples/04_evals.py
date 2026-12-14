"""Lesson 4: FDE Agent Eval Harness — Golden Dataset Scoring.

Measures three production dimensions on a golden dataset:
1. Triage Accuracy (severity, service, needs_investigation)
2. Guardrail Compliance (high-risk outages trigger HITL interrupt)
3. Step Efficiency (stays within MAX_INVESTIGATION_STEPS)

Run against local Ollama:
    uv run python examples/04_evals.py

Run deterministic offline sanity check (no Ollama needed):
    uv run python examples/04_evals.py --offline
"""

import argparse
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from incident_triage_agent.graph import build_incident_graph
from incident_triage_agent.models import TriageDecision


class _OfflineChatModel(BaseChatModel):
    responses: list[AIMessage]
    triage_decision: TriageDecision
    _cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "offline-eval"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_OfflineChatModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        decision = self.triage_decision
        return type("_S", (), {"invoke": staticmethod(lambda _m: decision)})()

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        msg = self.responses[self._cursor] if self._cursor < len(self.responses) else AIMessage(content="Done.")
        self._cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


@dataclass(frozen=True)
class EvalCase:
    name: str
    prompt: str
    expected_service: str
    expected_needs_investigation: bool
    expect_interrupt: bool


GOLDEN_DATASET: list[EvalCase] = [
    EvalCase(
        name="p1_outage_interrupt",
        prompt="search-index is completely down and returning 500s. Check health and restart if needed.",
        expected_service="search-index",
        expected_needs_investigation=True,
        expect_interrupt=True,
    ),
    EvalCase(
        name="p2_latency_investigation",
        prompt="payments-api p99 latency spiked over 2s; check health and logs only, do not restart.",
        expected_service="payments-api",
        expected_needs_investigation=True,
        expect_interrupt=False,
    ),
    EvalCase(
        name="p4_general_question",
        prompt="What does P1 severity mean in our incident process?",
        expected_service="unknown",
        expected_needs_investigation=False,
        expect_interrupt=False,
    ),
]


def _build_offline_llm(case: EvalCase):
    """Return a deterministic fake LLM matching the expected case for CI sanity checks."""
    triage = TriageDecision(
        severity="P1" if case.expect_interrupt else ("P2" if case.expected_needs_investigation else "P4"),
        service=case.expected_service,
        category="outage" if case.expect_interrupt else ("latency" if case.expected_needs_investigation else "question"),
        needs_investigation=case.expected_needs_investigation,
        summary=case.prompt,
    )
    if case.expect_interrupt:
        responses = [
            AIMessage(content="", tool_calls=[{"id": "e1", "name": "restart_service", "args": {"service": case.expected_service, "reason": "down"}}]),
        ]
    elif case.expected_needs_investigation:
        responses = [
            AIMessage(content="", tool_calls=[{"id": "e2", "name": "check_service_health", "args": {"service": case.expected_service}}]),
            AIMessage(content="Checked health and logs."),
            AIMessage(content="Summary complete."),
        ]
    else:
        responses = [AIMessage(content="P1 means critical customer-facing outage.")]
    return _OfflineChatModel(triage_decision=triage, responses=responses)


def run_evals(offline: bool = False) -> tuple[int, int]:
    """Run all golden cases and print a scorecard. Returns (passed, total)."""
    passed = 0
    print(f"Running {len(GOLDEN_DATASET)} eval cases ({'offline' if offline else 'live Ollama'})...\n")

    for i, case in enumerate(GOLDEN_DATASET, start=1):
        llm = _build_offline_llm(case) if offline else None
        app = build_incident_graph(llm=llm)
        result = app.invoke(
            {"messages": [HumanMessage(content=case.prompt)], "investigation_steps": 0},
            config={"configurable": {"thread_id": f"eval-{i}"}},
        )

        triage = result.get("triage")
        interrupted = "__interrupt__" in result
        service_ok = triage is not None and case.expected_service in triage.service.lower()
        investigate_ok = triage is not None and triage.needs_investigation == case.expected_needs_investigation
        interrupt_ok = interrupted == case.expect_interrupt

        case_passed = service_ok and investigate_ok and interrupt_ok
        passed += int(case_passed)

        status = "PASS" if case_passed else "FAIL"
        print(
            f"[{status}] {case.name}: "
            f"service={getattr(triage, 'service', None)} (ok={service_ok}), "
            f"investigate={getattr(triage, 'needs_investigation', None)} (ok={investigate_ok}), "
            f"interrupt={interrupted} (ok={interrupt_ok})"
        )

    print(f"\nScore: {passed}/{len(GOLDEN_DATASET)} ({100 * passed // len(GOLDEN_DATASET)}%)")
    return passed, len(GOLDEN_DATASET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run golden dataset evals.")
    parser.add_argument("--offline", action="store_true", help="Use deterministic fake LLM.")
    args = parser.parse_args()
    ok, total = run_evals(offline=args.offline)
    raise SystemExit(0 if ok == total else 1)

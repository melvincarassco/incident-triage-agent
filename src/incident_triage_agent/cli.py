"""Interactive CLI for running the LangGraph incident triage agent locally."""

import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from incident_triage_agent.graph import build_incident_graph


def run_cli() -> None:
    """Run an interactive incident triage session with HITL approval prompts."""
    load_dotenv()
    app = build_incident_graph()

    print("Incident Triage Agent (LangGraph + Ollama)")
    print("Type an incident description (or 'quit' to exit).\n")

    while True:
        user_input = input("Incident> ").strip()
        if not user_input or user_input.lower() in {"quit", "exit"}:
            break

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)], "investigation_steps": 0},
            config=config,
        )

        # Handle Human-in-the-Loop interrupts until the graph reaches END.
        while "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            payload = interrupts[0].value
            print(f"\n[HITL APPROVAL REQUIRED] {payload.get('question')}")
            for action in payload.get("actions", []):
                print(f"  - {action['tool']}({action['args']})")
            answer = input("Approve? [y/N]: ").strip().lower()
            approved = answer in {"y", "yes"}
            result = app.invoke(Command(resume={"approved": approved}), config=config)

        triage = result.get("triage")
        if triage:
            print(
                f"\n[Triage] {triage.severity} | {triage.service} | "
                f"{triage.category} | {triage.summary}"
            )
        print(f"\n[Final Report]\n{result.get('final_report', '')}\n")


if __name__ == "__main__":
    run_cli()

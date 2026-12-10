# Incident Triage Agent (LangGraph + Ollama)

An enterprise incident-response and triage agent built with **LangGraph**, **LangChain**, and **local Ollama** (`qwen3`). Designed as a clean, production-patterned reference project for **Forward Deployed Engineer (FDE)** interviews.

## Architecture

```mermaid
flowchart TD
    START([START]) --> triage[triage: Structured TriageDecision]
    triage -->|needs_investigation = false| summarize[summarize: Final Report]
    triage -->|needs_investigation = true| investigate[investigate: LLM + Bound Tools]
    investigate -->|tool_calls: read-only| tools[tools: ToolNode]
    tools --> investigate
    investigate -->|tool_calls: restart_service| hitl[human_approval: interrupt]
    hitl -->|approved = true| high_risk[high_risk_tools: ToolNode]
    high_risk --> investigate
    hitl -->|approved = false| investigate
    investigate -->|no tool_calls OR max steps| summarize
    summarize --> END([END])
```

## FDE Interview Concepts Demonstrated

| Concept | Why It Matters in Production | Where to Look |
| :--- | :--- | :--- |
| **Explicit State & Reducers** | Predictable state machine with `add_messages` history merging | [state.py](src/incident_triage_agent/state.py) |
| **Structured Output Entry Gate** | Deterministic Pydantic `TriageDecision` before tool-calling | [models.py](src/incident_triage_agent/models.py) |
| **Tool Separation (Read vs. High-Risk)** | Isolate safe telemetry tools from state-mutating actions | [tools.py](src/incident_triage_agent/tools.py) |
| **Bounded ReAct Loop** | `MAX_INVESTIGATION_STEPS` prevents runaway token/tool loops | [nodes.py](src/incident_triage_agent/nodes.py) |
| **Human-in-the-Loop (HITL) + Checkpointing** | `interrupt()` + `MemorySaver` pauses before `restart_service` and resumes via `Command(resume=...)` | [nodes.py](src/incident_triage_agent/nodes.py), [graph.py](src/incident_triage_agent/graph.py) |
| **Deterministic CI Testing** | Scripted fake `BaseChatModel` tests all branches without an LLM server | [tests/test_graph.py](tests/test_graph.py) |

## Quickstart (Local Ollama)

1. **Start Ollama** and ensure `qwen3` is available:
   ```bash
   ollama serve
   ollama pull qwen3
   ```

2. **Install dependencies** with [`uv`](https://docs.astral.sh/uv/):
   ```bash
   uv sync
   cp .env.example .env
   ```

3. **Run the interactive CLI**:
   ```bash
   uv run python -m incident_triage_agent.cli
   ```
   Try prompts like:
   - `"search-index is returning 500s and appears completely down"` (triggers `triage` -> `investigate` -> tools -> `human_approval` interrupt!)
   - `"payments-api p99 latency is over 2 seconds"`
   - `"What does P1 severity mean?"` (skips investigation and goes straight to `summarize`)

## Running Tests

Tests use a deterministic `ScriptedChatModel` so they run fast with no external LLM required:

```bash
uv run pytest -v
```

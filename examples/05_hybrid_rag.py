"""Lesson 5: Hybrid RAG (BM25 + Semantic/Vector Fusion via RRF) in LangGraph.

Why Hybrid Search matters in FDE interviews:
- Exact identifiers (error codes like 'OOMKilled', 'exit code 137', 'pi_9821')
  often miss in pure vector search -> BM25 / lexical search catches them.
- Paraphrased symptoms ('customers cannot check out') miss in keyword search
  -> Vector / semantic search catches them.
- Reciprocal Rank Fusion (RRF) combines both ranked lists cleanly without
  needing to normalize incompatible raw scores.

Run with:
    uv run python examples/05_hybrid_rag.py
"""

import math
import re
from collections import Counter
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

RUNBOOK_DOCS = [
    {
        "id": "rb-oom",
        "title": "Search Index OOMKilled (Exit Code 137)",
        "text": "If search-index fails with OOMKilled or exit code 137 on shard-03, check heap limits and restart the pod after human approval.",
        "tags": ["memory", "crash", "outage", "replicas", "down"],
    },
    {
        "id": "rb-pool",
        "title": "Payments API ConnectionPoolExhausted",
        "text": "When payments-api logs ConnectionPoolExhausted or checkout timeouts to stripe-gateway, inspect DB max_connections before restarting.",
        "tags": ["slow", "latency", "checkout", "timeout", "database"],
    },
    {
        "id": "rb-auth",
        "title": "Auth Service JWKS Key Rotation",
        "text": "If auth-service rejects valid JWTs, verify JWKS endpoint cache TTL and key rotation status.",
        "tags": ["login", "token", "401", "unauthorized", "jwt"],
    },
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_-]+", text.lower())


def bm25_rank(query: str, docs: list[dict]) -> list[str]:
    """Simple lexical scoring (exact error codes, service names, flags)."""
    q_tokens = set(_tokenize(query))
    scored = []
    for doc in docs:
        doc_tokens = Counter(_tokenize(f"{doc['title']} {doc['text']}"))
        score = sum(math.log(1 + doc_tokens[t]) for t in q_tokens if doc_tokens[t] > 0)
        scored.append((score, doc["id"]))
    scored.sort(reverse=True)
    return [doc_id for _, doc_id in scored]


def semantic_proxy_rank(query: str, docs: list[dict]) -> list[str]:
    """Lightweight concept/tag overlap proxy (swap for embeddings/vector DB in prod)."""
    q_tokens = set(_tokenize(query))
    scored = []
    for doc in docs:
        concept_tokens = set(doc["tags"]) | set(_tokenize(doc["title"]))
        overlap = len(q_tokens & concept_tokens)
        scored.append((overlap, doc["id"]))
    scored.sort(reverse=True)
    return [doc_id for _, doc_id in scored]


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: 1 / (k + rank) across retrievers."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


@tool
def hybrid_search_runbooks(query: str) -> str:
    """Retrieve the most relevant runbook using Hybrid Search (BM25 + Semantic + RRF)."""
    lexical = bm25_rank(query, RUNBOOK_DOCS)
    semantic = semantic_proxy_rank(query, RUNBOOK_DOCS)
    fused_ids = rrf_fuse([lexical, semantic])[:2]

    by_id = {d["id"]: d for d in RUNBOOK_DOCS}
    results = [f"[{by_id[i]['id']}] {by_id[i]['title']}: {by_id[i]['text']}" for i in fused_ids]
    return "\n".join(results)


class RagState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


llm = ChatOllama(model="qwen3", temperature=0).bind_tools([hybrid_search_runbooks])


def agent_node(state: RagState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(RagState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode([hybrid_search_runbooks]))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
app = builder.compile()


if __name__ == "__main__":
    print("Direct Hybrid Retrieval Test:")
    print(hybrid_search_runbooks.invoke({"query": "exit code 137 on search-index"}))
    print("\n--- Live Agent Run ---")
    res = app.invoke(
        {"messages": [HumanMessage(content="Customers cannot check out because of ConnectionPoolExhausted. Which runbook applies?")]}
    )
    print(res["messages"][-1].content)

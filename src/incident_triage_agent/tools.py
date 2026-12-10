"""Enterprise incident-response tools exposed to the LangGraph agent."""

from langchain_core.tools import tool

# Deterministic mock telemetry store for local learning, demos, and CI tests.
SERVICE_REGISTRY: dict[str, dict[str, str]] = {
    "payments-api": {
        "status": "degraded",
        "error_rate": "18.4%",
        "p99_latency_ms": "2450",
        "last_deploy": "v2.14.0 (22m ago)",
    },
    "auth-service": {
        "status": "healthy",
        "error_rate": "0.1%",
        "p99_latency_ms": "42",
        "last_deploy": "v1.9.3 (3d ago)",
    },
    "search-index": {
        "status": "down",
        "error_rate": "100.0%",
        "p99_latency_ms": "timeout",
        "last_deploy": "v4.2.1 (8m ago)",
    },
}

RUNBOOKS: dict[str, str] = {
    "outage": (
        "Runbook [OUTAGE]: 1) Verify health and recent logs. "
        "2) Check if a recent deploy correlates with the outage. "
        "3) If error_rate > 50% or status is down, request human approval before restarting the service."
    ),
    "latency": (
        "Runbook [LATENCY]: 1) Inspect p99 latency and error_rate. "
        "2) Check logs for downstream timeouts or connection pool exhaustion. "
        "3) Restart service only if connection pool is wedged and human approves."
    ),
    "database": (
        "Runbook [DATABASE]: 1) Check logs for lock contention or pool exhaustion. "
        "2) Avoid blind restarts; escalate with root-cause evidence."
    ),
    "auth": (
        "Runbook [AUTH]: 1) Check auth-service health and token validation errors in logs. "
        "2) Verify JWKS/key rotation status before taking action."
    ),
}

RECENT_LOGS: dict[str, list[str]] = {
    "payments-api": [
        "ERROR [pool] ConnectionPoolExhausted: max_connections=100 reached (waiting=48)",
        "WARN  [checkout] Downstream stripe-gateway timeout after 2000ms",
        "ERROR [worker] Failed to process payment intent pi_9821: DB pool timeout",
    ],
    "search-index": [
        "FATAL [bootstrap] Failed to bind shard-03: OOMKilled (exit code 137)",
        "ERROR [router] Zero healthy replicas available for index 'catalog_prod'",
    ],
    "auth-service": [
        "INFO  [health] All JWKS keys valid; token verification latency nominal",
    ],
}


@tool
def check_service_health(service: str) -> str:
    """Check current health status, error rate, p99 latency, and last deploy for a service."""
    key = service.strip().lower()
    metrics = SERVICE_REGISTRY.get(key)
    if not metrics:
        known = ", ".join(sorted(SERVICE_REGISTRY))
        return f"Service '{service}' not found in registry. Known services: {known}."
    return (
        f"Service '{key}': status={metrics['status']}, "
        f"error_rate={metrics['error_rate']}, "
        f"p99_latency_ms={metrics['p99_latency_ms']}, "
        f"last_deploy={metrics['last_deploy']}"
    )


@tool
def search_runbook(category: str, service: str = "") -> str:
    """Look up the standard operating procedure (runbook) for an incident category."""
    key = category.strip().lower()
    runbook = RUNBOOKS.get(key, "No specific runbook found. Gather health + logs and summarize.")
    if service:
        return f"[{service}] {runbook}"
    return runbook


@tool
def fetch_recent_logs(service: str, limit: int = 5) -> str:
    """Fetch the most recent log lines for a given service."""
    key = service.strip().lower()
    logs = RECENT_LOGS.get(key)
    if not logs:
        return f"No logs available for service '{service}'."
    bounded = logs[: max(1, min(limit, 10))]
    return "\n".join(bounded)


@tool
def restart_service(service: str, reason: str) -> str:
    """Restart a degraded or down service. High-risk action requiring human approval."""
    key = service.strip().lower()
    if key not in SERVICE_REGISTRY:
        return f"Cannot restart unknown service '{service}'."
    return f"ACTION EXECUTED: Restarted '{key}' (reason: {reason}). Health check scheduled."


INVESTIGATION_TOOLS = [check_service_health, search_runbook, fetch_recent_logs]
HIGH_RISK_TOOLS = [restart_service]
ALL_TOOLS = INVESTIGATION_TOOLS + HIGH_RISK_TOOLS

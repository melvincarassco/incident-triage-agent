"""Pydantic schemas for structured triage decisions and remediation actions."""

from typing import Literal

from pydantic import BaseModel, Field


class TriageDecision(BaseModel):
    """Structured output produced by the initial triage node."""

    severity: Literal["P1", "P2", "P3", "P4"] = Field(
        description="Incident severity: P1 (critical outage), P2 (major degradation), P3 (minor), P4 (low/question)."
    )
    service: Literal["payments-api", "auth-service", "search-index", "unknown"] = Field(
        description="Primary affected service name, or 'unknown' if no specific service is affected."
    )
    category: Literal["outage", "latency", "auth", "database", "question"] = Field(
        description="High-level incident category for routing and runbook lookup."
    )
    needs_investigation: bool = Field(
        description="True if tools should be used to inspect service health, logs, or runbooks."
    )
    summary: str = Field(
        description="Concise one-sentence summary of the reported issue."
    )

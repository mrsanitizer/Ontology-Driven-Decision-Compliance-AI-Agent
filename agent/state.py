"""Typed state schema passed between LangGraph decision nodes."""

from __future__ import annotations

from typing import TypedDict

from ontology.schema import (
    AccountContext,
    FinalComplianceDecision,
    PolicyCitation,
    ProposedDecision,
)


class AgentState(TypedDict, total=False):
    """Shared state flowing through the 5-node compliance decision graph."""

    loan_id: str
    account: AccountContext
    retrieved_policies: list[PolicyCitation]
    proposed_decision: ProposedDecision
    final_decision: FinalComplianceDecision
    audit_log_id: str | None
    escalation_ticket_id: str | None
    llm_fallback_used: bool

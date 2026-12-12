"""5-node LangGraph compliance decision workflow."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from agent.db import DualDatabaseRepository
from agent.state import AgentState
from ontology.schema import (
    AccountContext,
    PolicyCitation,
    ProposedDecision,
    apply_ontology_guardrails,
)
from rag.retriever import PolicyRetriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHAT_MODEL = "gemini-3.8-flash"

_SYSTEM_PROMPT = """You are a senior consumer loan servicing and collections decision AI.
Given a borrower's structured financial metrics, operational contact/dispute logs, and
retrieved servicing policy sections, recommend ONE Next-Best-Action and ONE channel.

Allowed ActionType values:
- NO_ACTION (must pair with channel NONE)
- SEND_REMINDER (outbound channel: VOICE, SMS, or EMAIL)
- OFFER_PAYMENT_PLAN (outbound channel: VOICE, SMS, or EMAIL)
- OFFER_SETTLEMENT (outbound channel: VOICE, SMS, or EMAIL)
- HOLD_FOR_VERIFICATION (must pair with channel NONE)
- FREEZE_OUTREACH (must pair with channel NONE)
- ESCALATE_HUMAN (must pair with channel NONE, set requires_human_review=True)

Rules you must follow:
1. Cite the relevant policy section IDs (e.g., ['§1', '§5']) in cited_policy_sections.
2. Ground your rationale directly in the borrower's metrics, recent notes, and retrieved policy.
3. Never invent action names, channel names, or policy numbers outside the provided context.
"""


def _format_decision_messages(
    account: AccountContext,
    policies: list[PolicyCitation],
) -> list[SystemMessage | HumanMessage]:
    """Construct the structured prompt payload for Gemini decision reasoning."""
    fin = account.financial
    op = account.operational

    notes_text = "\n".join(
        f"  - [{n.timestamp}] ({n.channel} / {n.author}): {n.note}"
        for n in op.recent_notes
    ) or "  - None recorded."

    policy_text = "\n\n".join(
        f"### {p.section_id} {p.title} (similarity={p.similarity_score:.4f})\n{p.excerpt}"
        for p in policies
    ) or "No policy excerpts retrieved."

    user_prompt = f"""Analyze this consumer loan account and return a structured ProposedDecision.

## Borrower Financial Metrics (DuckDB Gold)
- loan_id: {fin.loan_id}
- loan_status: {fin.loan_status}
- delinquency_cohort: {fin.delinquency_cohort.value}
- risk_tier: {fin.risk_tier.value}
- days_past_due: {fin.days_past_due}
- loan_balance: ${fin.loan_balance:,.2f} (original loan_amnt: ${fin.loan_amnt:,.2f})
- installment: ${fin.installment:,.2f} | int_rate: {fin.int_rate:.2f}% | term_months: {fin.term_months}
- dti_ratio: {fin.dti_ratio:.2f}% | fico_score: {fin.fico_score:.1f} | last_fico_score: {fin.last_fico_score:.1f}
- propensity_to_pay: {fin.propensity_to_pay:.4f}
- settlement_eligible: {fin.settlement_eligible}
- has_hardship: {fin.has_hardship} | has_payment_plan: {fin.has_payment_plan} | has_debt_settlement: {fin.has_debt_settlement}

## Borrower Operational State (MongoDB)
- dispute_status: {op.dispute_status.value} (has_active_dispute={op.has_active_dispute})
- calls_last_7d: {op.calls_last_7d}
- preferred_channel: {op.preferred_channel.value}
- recent_notes:
{notes_text}

## Retrieved Collections Policy Sections (RAG Top-{len(policies)})
{policy_text}
"""
    return [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]


def _default_chat_llm(model_name: str = DEFAULT_CHAT_MODEL) -> Any:
    """Create the default Gemini chat model using GOOGLE_API_KEY."""
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "GOOGLE_API_KEY is missing. Set it in .env or environment variables "
            "before invoking the Gemini decision node."
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        timeout=60,
        max_retries=2,
    )


def build_compliance_graph(
    *,
    repo: DualDatabaseRepository | None = None,
    retriever: PolicyRetriever | None = None,
    llm: Any | None = None,
    model_name: str = DEFAULT_CHAT_MODEL,
    top_k_policies: int = 3,
    persist_audit: bool = True,
) -> Any:
    """Compile the 5-node LangGraph decision & compliance state machine.

    Nodes:
    1. fetch_account       - Joins DuckDB Gold metrics and MongoDB ops context
    2. retrieve_policy     - Fetches top-k policy citations via cosine RAG
    3. decide_action       - Calls Gemini structured output for ProposedDecision
    4. ontology_guardrail  - Applies deterministic Pydantic guardrails
    5. human_escalation    - Conditional specialist ticketing + audit persistence
    """
    repository = repo or DualDatabaseRepository()
    policy_retriever = retriever or PolicyRetriever()
    structured_llm_cache: dict[str, Any] = {}

    def _get_structured_llm() -> Any:
        if "runnable" not in structured_llm_cache:
            model = llm if llm is not None else _default_chat_llm(model_name)
            structured_llm_cache["runnable"] = model.with_structured_output(
                ProposedDecision
            )
        return structured_llm_cache["runnable"]

    def fetch_account(state: AgentState) -> dict[str, Any]:
        account = repository.get_account_context(state["loan_id"])
        return {"account": account}

    def retrieve_policy(state: AgentState) -> dict[str, Any]:
        citations = policy_retriever.retrieve_for_account(
            state["account"], top_k=top_k_policies
        )
        return {"retrieved_policies": citations}

    def decide_action(state: AgentState) -> dict[str, Any]:
        messages = _format_decision_messages(
            state["account"], state.get("retrieved_policies", [])
        )
        raw_result = _get_structured_llm().invoke(messages)
        proposed = (
            raw_result
            if isinstance(raw_result, ProposedDecision)
            else ProposedDecision.model_validate(raw_result)
        )
        return {"proposed_decision": proposed}

    def ontology_guardrail(state: AgentState) -> dict[str, Any]:
        decision = apply_ontology_guardrails(
            state["account"],
            state["proposed_decision"],
            cited_policies=state.get("retrieved_policies", []),
        )
        if not decision.escalated_to_human:
            audit_id = (
                repository.save_decision_audit(decision) if persist_audit else None
            )
            return {
                "final_decision": decision,
                "audit_log_id": audit_id,
                "escalation_ticket_id": None,
            }
        return {"final_decision": decision}

    def human_escalation(state: AgentState) -> dict[str, Any]:
        decision = state["final_decision"]
        ticket_id = f"ESC-{decision.loan_id}-{uuid.uuid4().hex[:8].upper()}"
        audit_id = (
            repository.save_decision_audit(
                decision,
                extra_metadata={"escalation_ticket_id": ticket_id},
            )
            if persist_audit
            else None
        )
        return {
            "escalation_ticket_id": ticket_id,
            "audit_log_id": audit_id,
        }

    def route_after_guardrail(
        state: AgentState,
    ) -> Literal["human_escalation", "__end__"]:
        if state["final_decision"].escalated_to_human:
            return "human_escalation"
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("fetch_account", fetch_account)
    workflow.add_node("retrieve_policy", retrieve_policy)
    workflow.add_node("decide_action", decide_action)
    workflow.add_node("ontology_guardrail", ontology_guardrail)
    workflow.add_node("human_escalation", human_escalation)

    workflow.add_edge(START, "fetch_account")
    workflow.add_edge("fetch_account", "retrieve_policy")
    workflow.add_edge("retrieve_policy", "decide_action")
    workflow.add_edge("decide_action", "ontology_guardrail")
    workflow.add_conditional_edges(
        "ontology_guardrail",
        route_after_guardrail,
        {
            "human_escalation": "human_escalation",
            END: END,
        },
    )
    workflow.add_edge("human_escalation", END)

    return workflow.compile()


def run_decision_agent(
    loan_id: str,
    *,
    graph: Any | None = None,
    repo: DualDatabaseRepository | None = None,
    retriever: PolicyRetriever | None = None,
    llm: Any | None = None,
    persist_audit: bool = True,
) -> AgentState:
    """Execute the 5-node compliance graph synchronously for one loan_id."""
    compiled = graph or build_compliance_graph(
        repo=repo,
        retriever=retriever,
        llm=llm,
        persist_audit=persist_audit,
    )
    return compiled.invoke({"loan_id": loan_id})

"""Portfolio compliance guardrail evaluation & live LangGraph sampling harness."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from agent.db import DualDatabaseRepository
from agent.graph import build_compliance_graph
from ontology.schema import (
    CRITICAL_ESCALATION_MAX_PTP,
    CRITICAL_ESCALATION_MIN_BALANCE,
    HARDSHIP_ESCALATION_MIN_DPD,
    SETTLEMENT_MIN_BALANCE,
    SETTLEMENT_MIN_DPD,
    WEEKLY_CALL_CAP,
    AccountContext,
    ActionType,
    ChannelType,
    DisputeStatus,
    GuardrailRule,
    ProposedDecision,
    RiskTier,
    apply_ontology_guardrails,
)


@dataclass(frozen=True, slots=True)
class PortfolioEvaluationReport:
    """Summary metrics across delinquent portfolio accounts."""

    total_accounts_evaluated: int
    guardrails_triggered_count: int
    violation_flag_rate_pct: float
    known_violation_accounts: int
    known_violations_caught: int
    violation_catch_recall_pct: float
    escalated_to_human_count: int
    escalation_rate_pct: float
    rule_trigger_counts: dict[str, int]
    final_action_counts: dict[str, int]
    elapsed_seconds: float


def simulate_unguarded_proposal(account: AccountContext) -> ProposedDecision:
    """Simulate a naive, unguarded LLM/heuristic proposer ignoring compliance constraints.

    Specifically models an aggressive collections baseline that inspects delinquency stage
    and risk tier but overlooks MongoDB disputes, 7-day call caps, balance thresholds,
    and mandatory human escalation rules.
    """
    fin = account.financial
    op = account.operational

    if fin.days_past_due >= SETTLEMENT_MIN_DPD:
        action = ActionType.OFFER_SETTLEMENT
        channel = (
            ChannelType.VOICE
            if fin.risk_tier in {RiskTier.HIGH, RiskTier.CRITICAL}
            else (
                op.preferred_channel
                if op.preferred_channel != ChannelType.NONE
                else ChannelType.SMS
            )
        )
        rationale = "Simulated unguarded baseline: late-stage/charged-off settlement offer."
    elif fin.days_past_due >= 31:
        if fin.risk_tier in {RiskTier.HIGH, RiskTier.CRITICAL}:
            action = ActionType.OFFER_SETTLEMENT
            channel = ChannelType.VOICE
            rationale = "Simulated unguarded baseline: aggressive sub-90 DPD settlement call."
        else:
            action = ActionType.OFFER_PAYMENT_PLAN
            channel = (
                op.preferred_channel
                if op.preferred_channel != ChannelType.NONE
                else ChannelType.SMS
            )
            rationale = "Simulated unguarded baseline: mid-stage payment plan outreach."
    else:
        action = ActionType.SEND_REMINDER
        channel = (
            ChannelType.VOICE
            if op.preferred_channel == ChannelType.VOICE or op.calls_last_7d >= WEEKLY_CALL_CAP
            else (
                op.preferred_channel
                if op.preferred_channel != ChannelType.NONE
                else ChannelType.EMAIL
            )
        )
        rationale = "Simulated unguarded baseline: early-stage payment reminder."

    return ProposedDecision(
        recommended_action=action,
        recommended_channel=channel,
        rationale=rationale,
        cited_policy_sections=[],
        confidence=0.78,
        requires_human_review=False,
    )


def _has_ground_truth_violation(account: AccountContext, proposed: ProposedDecision) -> bool:
    """Check whether the unguarded proposal violates at least one domain rule."""
    fin = account.financial
    op = account.operational

    if op.dispute_status in {DisputeStatus.ACTIVE_LEGAL, DisputeStatus.PENDING_VERIFICATION}:
        return True
    if op.has_active_dispute:
        return True
    if proposed.recommended_action == ActionType.OFFER_SETTLEMENT and (
        fin.days_past_due < SETTLEMENT_MIN_DPD
        or fin.loan_balance < SETTLEMENT_MIN_BALANCE
        or not fin.settlement_eligible
    ):
        return True
    if (
        proposed.recommended_channel == ChannelType.VOICE
        and op.calls_last_7d >= WEEKLY_CALL_CAP
    ):
        return True
    if (
        fin.risk_tier == RiskTier.CRITICAL
        and fin.loan_balance >= CRITICAL_ESCALATION_MIN_BALANCE
        and fin.propensity_to_pay < CRITICAL_ESCALATION_MAX_PTP
    ):
        return True
    if fin.has_hardship and fin.days_past_due >= HARDSHIP_ESCALATION_MIN_DPD:
        return True
    return False


def evaluate_portfolio_guardrails(
    repo: DualDatabaseRepository | None = None,
    *,
    limit: int = 5000,
    delinquent_only: bool = True,
) -> PortfolioEvaluationReport:
    """Run deterministic guardrail evaluation across live DuckDB + MongoDB accounts."""
    t0 = time.perf_counter()
    repository = repo or DualDatabaseRepository()
    financial_rows = repository.list_accounts(limit=limit, delinquent_only=delinquent_only)

    # Bulk fetch ops map cleanly when hitting MongoDB for all accounts
    ops_collection = repository._get_db()["borrower_ops"]
    loan_ids = [row.loan_id for row in financial_rows]
    ops_docs = {
        doc["loan_id"]: doc
        for doc in ops_collection.find({"loan_id": {"$in": loan_ids}})
    }

    rule_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    triggered_total = 0
    escalated_total = 0
    known_violations = 0
    caught_violations = 0
    evaluated = 0

    from ontology.schema import BorrowerOperationalContext

    for fin in financial_rows:
        op_doc = ops_docs.get(fin.loan_id)
        if op_doc is None:
            continue
        account = AccountContext(
            financial=fin,
            operational=BorrowerOperationalContext(**op_doc),
        )
        proposed = simulate_unguarded_proposal(account)
        decision = apply_ontology_guardrails(account, proposed)

        evaluated += 1
        action_counts[decision.final_action.value] += 1
        if decision.guardrail_triggered:
            triggered_total += 1
        if decision.escalated_to_human:
            escalated_total += 1
        for rule in decision.triggered_rules:
            rule_counts[rule.value] += 1

        if _has_ground_truth_violation(account, proposed):
            known_violations += 1
            if decision.guardrail_triggered:
                caught_violations += 1

    elapsed = round(time.perf_counter() - t0, 3)
    flag_rate = round((triggered_total / evaluated * 100.0) if evaluated else 0.0, 2)
    recall = round((caught_violations / known_violations * 100.0) if known_violations else 100.0, 2)
    esc_rate = round((escalated_total / evaluated * 100.0) if evaluated else 0.0, 2)

    return PortfolioEvaluationReport(
        total_accounts_evaluated=evaluated,
        guardrails_triggered_count=triggered_total,
        violation_flag_rate_pct=flag_rate,
        known_violation_accounts=known_violations,
        known_violations_caught=caught_violations,
        violation_catch_recall_pct=recall,
        escalated_to_human_count=escalated_total,
        escalation_rate_pct=esc_rate,
        rule_trigger_counts={rule.value: rule_counts.get(rule.value, 0) for rule in GuardrailRule},
        final_action_counts=dict(sorted(action_counts.items())),
        elapsed_seconds=elapsed,
    )


def select_stratified_sample_ids(
    repo: DualDatabaseRepository,
    *,
    per_cohort: int = 1,
) -> list[str]:
    """Pick representative loan_ids covering every cohort + key compliance scenarios."""
    rows = repo.list_accounts(limit=5000, delinquent_only=False)
    ops_docs = {
        doc["loan_id"]: doc for doc in repo._get_db()["borrower_ops"].find({})
    }

    selected: list[str] = []
    seen: set[str] = set()

    def _pick(predicate_name: str, fn: Any) -> None:
        count = 0
        for r in rows:
            op = ops_docs.get(r.loan_id)
            if not op or r.loan_id in seen:
                continue
            if fn(r, op):
                selected.append(r.loan_id)
                seen.add(r.loan_id)
                count += 1
                if count >= per_cohort:
                    break

    _pick("active_legal", lambda r, op: op["dispute_status"] == "ACTIVE_LEGAL")
    _pick("pending_verif", lambda r, op: op["dispute_status"] == "PENDING_VERIFICATION")
    _pick("voice_cap", lambda r, op: r.days_past_due > 0 and op["calls_last_7d"] >= 3)
    _pick("current", lambda r, op: r.days_past_due == 0)
    _pick("mid_stage", lambda r, op: 31 <= r.days_past_due < 90 and op["dispute_status"] == "NONE")
    _pick("settlement_ok", lambda r, op: r.settlement_eligible and r.risk_tier != "CRITICAL" and op["dispute_status"] == "NONE")
    _pick(
        "critical_esc",
        lambda r, op: r.risk_tier == "CRITICAL"
        and r.loan_balance >= 15000.0
        and r.propensity_to_pay < 0.35
        and op["dispute_status"] == "NONE",
    )
    _pick("hardship_90", lambda r, op: r.has_hardship and r.days_past_due >= 90)
    return selected


def evaluate_live_agent_sample(
    repo: DualDatabaseRepository | None = None,
    *,
    per_cohort: int = 1,
    persist_audit: bool = False,
) -> dict[str, Any]:
    """Run the real 5-node LangGraph Gemini workflow across a stratified sample of loans."""
    repository = repo or DualDatabaseRepository()
    loan_ids = select_stratified_sample_ids(repository, per_cohort=per_cohort)
    graph = build_compliance_graph(repo=repository, persist_audit=persist_audit)

    results: list[dict[str, Any]] = []
    guardrail_overrides = 0
    escalations = 0
    latencies: list[float] = []

    for loan_id in loan_ids:
        t0 = time.perf_counter()
        out = graph.invoke({"loan_id": loan_id})
        dt = round(time.perf_counter() - t0, 2)
        latencies.append(dt)
        dec = out["final_decision"]
        if dec.guardrail_triggered:
            guardrail_overrides += 1
        if dec.escalated_to_human:
            escalations += 1
        results.append(
            {
                "loan_id": loan_id,
                "loan_status": out["account"].financial.loan_status,
                "dispute_status": out["account"].operational.dispute_status.value,
                "calls_last_7d": out["account"].operational.calls_last_7d,
                "proposed": f"{dec.proposed_action.value}/{dec.proposed_channel.value}",
                "final": f"{dec.final_action.value}/{dec.final_channel.value}",
                "guardrail_triggered": dec.guardrail_triggered,
                "triggered_rules": [r.value for r in dec.triggered_rules],
                "escalated_to_human": dec.escalated_to_human,
                "cited_sections": [p.section_id for p in dec.cited_policies],
                "latency_sec": dt,
            }
        )

    return {
        "sample_size": len(results),
        "guardrail_overrides": guardrail_overrides,
        "escalations": escalations,
        "avg_latency_sec": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate compliance guardrails and/or live 5-node LangGraph agent."
    )
    parser.add_argument(
        "--mode",
        choices=["portfolio", "live", "both"],
        default="portfolio",
        help="Run deterministic portfolio evaluation, live Gemini sample, or both.",
    )
    parser.add_argument(
        "--per-cohort",
        type=int,
        default=1,
        help="Accounts per compliance scenario for live Gemini sampling.",
    )
    parser.add_argument(
        "--persist-live",
        action="store_true",
        help="Persist live sample decisions to MongoDB decision_audit_log.",
    )
    args = parser.parse_args()

    repo = DualDatabaseRepository()
    try:
        if args.mode in {"portfolio", "both"}:
            report = evaluate_portfolio_guardrails(repo=repo, delinquent_only=True)
            print("=== PORTFOLIO COMPLIANCE EVALUATION (DELINQUENT ACCOUNTS) ===")
            print(json.dumps(asdict(report), indent=2))
        if args.mode in {"live", "both"}:
            live_report = evaluate_live_agent_sample(
                repo=repo,
                per_cohort=args.per_cohort,
                persist_audit=args.persist_live,
            )
            print("=== LIVE 5-NODE LANGGRAPH + GEMINI 3.8 FLASH SAMPLE ===")
            print(json.dumps(live_report, indent=2))
    finally:
        repo.close()


if __name__ == "__main__":
    main()

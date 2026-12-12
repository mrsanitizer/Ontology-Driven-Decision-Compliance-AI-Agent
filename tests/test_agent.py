"""Unit tests for dual-DB repository, 5-node LangGraph workflow, and evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from agent.db import AccountNotFoundError, DualDatabaseRepository
from agent.evaluate import evaluate_portfolio_guardrails
from agent.graph import build_compliance_graph, run_decision_agent
from ontology.schema import (
    ActionType,
    ChannelType,
    GuardrailRule,
    ProposedDecision,
)
from rag.retriever import PolicyRetriever


class _FakeInsertResult:
    def __init__(self, inserted_id: str) -> None:
        self.inserted_id = inserted_id


class _FakeCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def sort(self, key_spec: list[tuple[str, int]]) -> _FakeCursor:
        field, direction = key_spec[0]
        self._docs.sort(key=lambda d: d.get(field, ""), reverse=(direction < 0))
        return self

    def limit(self, n: int) -> list[dict[str, Any]]:
        return self._docs[:n]


class _FakeCollection:
    def __init__(self, docs: list[dict[str, Any]] | None = None) -> None:
        self.docs: list[dict[str, Any]] = list(docs or [])

    def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self.docs:
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None

    def find(self, query: dict[str, Any]) -> _FakeCursor | list[dict[str, Any]]:
        if not query:
            return _FakeCursor(self.docs)
        if "loan_id" in query and isinstance(query["loan_id"], dict) and "$in" in query["loan_id"]:
            allowed = set(query["loan_id"]["$in"])
            return [dict(d) for d in self.docs if d.get("loan_id") in allowed]
        matched = [dict(d) for d in self.docs if all(d.get(k) == v for k, v in query.items())]
        return _FakeCursor(matched)

    def create_index(self, *args: Any, **kwargs: Any) -> str:
        return "idx"

    def insert_one(self, payload: dict[str, Any]) -> _FakeInsertResult:
        oid = f"audit-{len(self.docs) + 1}"
        stored = dict(payload)
        stored["_id"] = oid
        self.docs.append(stored)
        return _FakeInsertResult(oid)

    def count_documents(self, query: dict[str, Any]) -> int:
        return len(self.docs)


class _FakeMongoDB:
    def __init__(self, ops_docs: list[dict[str, Any]]) -> None:
        self.collections: dict[str, _FakeCollection] = {
            "borrower_ops": _FakeCollection(ops_docs),
            "decision_audit_log": _FakeCollection([]),
        }

    def __getitem__(self, name: str) -> _FakeCollection:
        return self.collections[name]


class _FakeAdmin:
    def command(self, name: str) -> dict[str, float]:
        return {"ok": 1.0}


class _FakeMongoClient:
    def __init__(self, ops_docs: list[dict[str, Any]]) -> None:
        self._db = _FakeMongoDB(ops_docs)
        self.admin = _FakeAdmin()

    def __getitem__(self, name: str) -> _FakeMongoDB:
        return self._db

    def close(self) -> None:
        return None


class _FakeEmbedder:
    def _vec(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            float(lowered.count("legal") + lowered.count("active_legal")) + 0.1,
            float(lowered.count("voice") + lowered.count("calls_last_7d")) + 0.1,
            float(lowered.count("settlement") + lowered.count("charged off")) + 0.1,
            float(lowered.count("payment_plan") + lowered.count("mid_stage")) + 0.1,
        ]

    def embed_documents(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return self._vec(text)


class _FakeStructuredLLM:
    def __init__(self, proposal: ProposedDecision) -> None:
        self._proposal = proposal
        self.calls = 0

    def with_structured_output(self, schema: Any) -> _FakeStructuredLLM:
        return self

    def invoke(self, messages: Any) -> ProposedDecision:
        self.calls += 1
        return self._proposal


def _build_test_repo(tmp_path: Path) -> DualDatabaseRepository:
    metrics_dir = tmp_path / "gold" / "borrower_metrics"
    cohorts_dir = tmp_path / "gold" / "cohort_summary"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    cohorts_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        [
            {
                "loan_id": "L100",
                "loan_amnt": 15000.0,
                "loan_balance": 11000.0,
                "term_months": 36,
                "int_rate": 14.0,
                "installment": 512.0,
                "annual_inc": 70000.0,
                "dti_ratio": 17.5,
                "fico_score": 685.0,
                "last_fico_score": 640.0,
                "delinq_2yrs": 1,
                "mths_since_last_delinq": 10,
                "loan_status": "Late (31-120 days)",
                "grade": "C",
                "sub_grade": "C2",
                "purpose": "debt_consolidation",
                "addr_state": "CA",
                "home_ownership": "RENT",
                "has_hardship": False,
                "has_debt_settlement": False,
                "has_payment_plan": False,
                "days_past_due": 60,
                "delinquency_cohort": "MID_STAGE",
                "propensity_to_pay": 0.56,
                "risk_tier": "MEDIUM",
                "settlement_eligible": False,
            },
            {
                "loan_id": "L200",
                "loan_amnt": 25000.0,
                "loan_balance": 21000.0,
                "term_months": 60,
                "int_rate": 18.5,
                "installment": 640.0,
                "annual_inc": 52000.0,
                "dti_ratio": 29.0,
                "fico_score": 665.0,
                "last_fico_score": 580.0,
                "delinq_2yrs": 2,
                "mths_since_last_delinq": 3,
                "loan_status": "Charged Off",
                "grade": "D",
                "sub_grade": "D4",
                "purpose": "credit_card",
                "addr_state": "TX",
                "home_ownership": "MORTGAGE",
                "has_hardship": False,
                "has_debt_settlement": False,
                "has_payment_plan": False,
                "days_past_due": 180,
                "delinquency_cohort": "CHARGE_OFF_OR_DEFAULT",
                "propensity_to_pay": 0.22,
                "risk_tier": "CRITICAL",
                "settlement_eligible": True,
            },
        ]
    )
    df.to_parquet(metrics_dir / "part-0.parquet", index=False)

    cohort_df = pd.DataFrame(
        [
            {
                "delinquency_cohort": "MID_STAGE",
                "risk_tier": "MEDIUM",
                "account_count": 1,
                "total_balance": 11000.0,
                "avg_loan_balance": 11000.0,
                "avg_dti_ratio": 17.5,
                "avg_days_past_due": 60.0,
                "avg_propensity_to_pay": 0.56,
                "settlement_eligible_count": 0,
            }
        ]
    )
    cohort_df.to_parquet(cohorts_dir / "part-0.parquet", index=False)

    ops_docs = [
        {
            "loan_id": "L100",
            "calls_last_7d": 4,
            "preferred_channel": "SMS",
            "has_active_dispute": False,
            "dispute_status": "NONE",
            "recent_notes": [
                {
                    "timestamp": "2026-12-01T10:00:00+00:00",
                    "channel": "SMS",
                    "author": "ops",
                    "note": "Borrower requested SMS follow-up.",
                }
            ],
        },
        {
            "loan_id": "L200",
            "calls_last_7d": 1,
            "preferred_channel": "EMAIL",
            "has_active_dispute": True,
            "dispute_status": "ACTIVE_LEGAL",
            "recent_notes": [
                {
                    "timestamp": "2026-12-02T14:00:00+00:00",
                    "channel": "EMAIL",
                    "author": "legal_team",
                    "note": "Attorney letter received on account.",
                }
            ],
        },
    ]

    return DualDatabaseRepository(
        borrower_metrics_path=metrics_dir,
        cohort_summary_path=cohorts_dir,
        mongo_client=_FakeMongoClient(ops_docs),
    )


def test_graph_runs_without_escalation_and_persists_audit(tmp_path: Path) -> None:
    repo = _build_test_repo(tmp_path)
    retriever = PolicyRetriever(
        cache_path=tmp_path / "rag_cache.npz",
        embedder=_FakeEmbedder(),
    )
    llm = _FakeStructuredLLM(
        ProposedDecision(
            recommended_action=ActionType.OFFER_PAYMENT_PLAN,
            recommended_channel=ChannelType.VOICE,  # violates calls_last_7d == 4!
            rationale="Offer mid-stage workout.",
            cited_policy_sections=["§4", "§5"],
            confidence=0.87,
            requires_human_review=False,
        )
    )

    state = run_decision_agent("L100", repo=repo, retriever=retriever, llm=llm)
    decision = state["final_decision"]

    assert llm.calls == 1
    assert len(state["retrieved_policies"]) == 3
    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.WEEKLY_VOICE_CAP]
    assert decision.final_action == ActionType.OFFER_PAYMENT_PLAN
    assert decision.final_channel == ChannelType.SMS
    assert decision.escalated_to_human is False
    assert state["escalation_ticket_id"] is None
    assert state["audit_log_id"] == "audit-1"

    history = repo.get_audit_history("L100")
    assert len(history) == 1
    assert history[0]["final_channel"] == "SMS"


def test_graph_routes_to_human_escalation_on_legal_dispute(tmp_path: Path) -> None:
    repo = _build_test_repo(tmp_path)
    retriever = PolicyRetriever(
        cache_path=tmp_path / "rag_cache.npz",
        embedder=_FakeEmbedder(),
    )
    llm = _FakeStructuredLLM(
        ProposedDecision(
            recommended_action=ActionType.OFFER_SETTLEMENT,
            recommended_channel=ChannelType.EMAIL,
            rationale="Account charged off 180 DPD.",
            cited_policy_sections=["§6"],
            confidence=0.81,
            requires_human_review=False,
        )
    )

    graph = build_compliance_graph(repo=repo, retriever=retriever, llm=llm)
    state = graph.invoke({"loan_id": "L200"})
    decision = state["final_decision"]

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.LEGAL_DISPUTE_FREEZE]
    assert decision.final_action == ActionType.FREEZE_OUTREACH
    assert decision.final_channel == ChannelType.NONE
    assert decision.escalated_to_human is True
    assert state["escalation_ticket_id"] is not None
    assert state["escalation_ticket_id"].startswith("ESC-L200-")

    history = repo.get_audit_history("L200")
    assert len(history) == 1
    assert history[0]["escalation_ticket_id"] == state["escalation_ticket_id"]


def test_repository_missing_account_and_health_checks(tmp_path: Path) -> None:
    repo = _build_test_repo(tmp_path)
    health = repo.ping()
    assert health["duckdb_gold_accounts"] == 2
    assert health["mongodb_borrower_ops"] == 2
    assert len(repo.list_cohort_summaries()) == 1

    with pytest.raises(AccountNotFoundError):
        repo.get_account_context("DOES_NOT_EXIST")


def test_portfolio_evaluator_achieves_100_percent_violation_recall(tmp_path: Path) -> None:
    repo = _build_test_repo(tmp_path)
    report = evaluate_portfolio_guardrails(repo=repo, delinquent_only=True)

    assert report.total_accounts_evaluated == 2
    assert report.guardrails_triggered_count == 1
    assert report.violation_flag_rate_pct == 50.0
    assert report.known_violation_accounts == 1
    assert report.known_violations_caught == 1
    assert report.violation_catch_recall_pct == 100.0
    assert report.escalated_to_human_count == 1

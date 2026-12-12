"""FastAPI microservice endpoint tests using isolated DuckDB & MongoDB test doubles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

from agent.db import DualDatabaseRepository
from api.main import create_app
from ontology.schema import ActionType, ChannelType, GuardrailRule, ProposedDecision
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

    def find(self, query: dict[str, Any]) -> _FakeCursor:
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


class _FakeMongoClient:
    def __init__(self, ops_docs: list[dict[str, Any]]) -> None:
        self._collections = {
            "borrower_ops": _FakeCollection(ops_docs),
            "decision_audit_log": _FakeCollection([]),
        }

        class _Admin:
            @staticmethod
            def command(name: str) -> dict[str, float]:
                return {"ok": 1.0}

        self.admin = _Admin()

    def __getitem__(self, name: str) -> dict[str, _FakeCollection]:
        return self._collections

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

    def with_structured_output(self, schema: Any) -> _FakeStructuredLLM:
        return self

    def invoke(self, messages: Any) -> ProposedDecision:
        return self._proposal


def _make_client(tmp_path: Path, proposal: ProposedDecision) -> TestClient:
    metrics_dir = tmp_path / "gold" / "borrower_metrics"
    cohorts_dir = tmp_path / "gold" / "cohort_summary"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    cohorts_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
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
    ).to_parquet(metrics_dir / "part-0.parquet", index=False)

    pd.DataFrame(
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
    ).to_parquet(cohorts_dir / "part-0.parquet", index=False)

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

    repo = DualDatabaseRepository(
        borrower_metrics_path=metrics_dir,
        cohort_summary_path=cohorts_dir,
        mongo_client=_FakeMongoClient(ops_docs),
    )
    retriever = PolicyRetriever(
        cache_path=tmp_path / "rag_cache.npz",
        embedder=_FakeEmbedder(),
    )
    app = create_app(
        repo=repo,
        retriever=retriever,
        llm=_FakeStructuredLLM(proposal),
    )
    return TestClient(app)


def test_health_and_cohorts_endpoints(tmp_path: Path) -> None:
    client = _make_client(
        tmp_path,
        ProposedDecision(
            recommended_action=ActionType.OFFER_PAYMENT_PLAN,
            recommended_channel=ChannelType.SMS,
            rationale="Standard workout.",
            cited_policy_sections=["§4"],
            confidence=0.9,
            requires_human_review=False,
        ),
    )

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "duckdb_gold_accounts": 2,
        "mongodb_borrower_ops": 2,
        "mongodb_audit_logs": 0,
    }

    cohorts = client.get("/cohorts")
    assert cohorts.status_code == 200
    assert cohorts.json()["count"] == 1
    assert cohorts.json()["cohorts"][0]["delinquency_cohort"] == "MID_STAGE"


def test_account_lookup_and_not_found(tmp_path: Path) -> None:
    client = _make_client(
        tmp_path,
        ProposedDecision(
            recommended_action=ActionType.SEND_REMINDER,
            recommended_channel=ChannelType.SMS,
            rationale="Reminder.",
            cited_policy_sections=["§3"],
            confidence=0.85,
        ),
    )

    found = client.get("/accounts/L100")
    assert found.status_code == 200
    body = found.json()
    assert body["financial"]["loan_id"] == "L100"
    assert body["operational"]["calls_last_7d"] == 4

    missing = client.get("/accounts/UNKNOWN_999")
    assert missing.status_code == 404


def test_decide_action_guardrail_override_and_audit_trail(tmp_path: Path) -> None:
    client = _make_client(
        tmp_path,
        ProposedDecision(
            recommended_action=ActionType.OFFER_SETTLEMENT,
            recommended_channel=ChannelType.VOICE,
            rationale="Attempt aggressive settlement call.",
            cited_policy_sections=["§6"],
            confidence=0.75,
        ),
    )

    resp = client.post("/decide-action", json={"loan_id": "L100"})
    assert resp.status_code == 200
    payload = resp.json()

    assert payload["audit_log_id"] == "audit-1"
    assert payload["escalation_ticket_id"] is None
    assert payload["decision"]["guardrail_triggered"] is True
    assert payload["decision"]["triggered_rules"] == [
        GuardrailRule.SETTLEMENT_ELIGIBILITY.value,
        GuardrailRule.WEEKLY_VOICE_CAP.value,
    ]
    assert payload["decision"]["final_action"] == ActionType.OFFER_PAYMENT_PLAN.value
    assert payload["decision"]["final_channel"] == ChannelType.SMS.value
    assert payload["account_summary"]["calls_last_7d"] == 4

    audit = client.get("/audit/L100")
    assert audit.status_code == 200
    assert audit.json()["count"] == 1
    assert audit.json()["audit_logs"][0]["final_channel"] == "SMS"


def test_decide_action_legal_escalation_and_validation_errors(tmp_path: Path) -> None:
    client = _make_client(
        tmp_path,
        ProposedDecision(
            recommended_action=ActionType.SEND_REMINDER,
            recommended_channel=ChannelType.EMAIL,
            rationale="Follow-up.",
            cited_policy_sections=["§4"],
            confidence=0.8,
        ),
    )

    escalated = client.post("/decide-action", json={"loan_id": "L200"})
    assert escalated.status_code == 200
    body = escalated.json()
    assert body["decision"]["final_action"] == ActionType.FREEZE_OUTREACH.value
    assert body["decision"]["final_channel"] == ChannelType.NONE.value
    assert body["decision"]["escalated_to_human"] is True
    assert body["escalation_ticket_id"].startswith("ESC-L200-")

    blank = client.post("/decide-action", json={"loan_id": "   "})
    assert blank.status_code == 422

    missing = client.post("/decide-action", json={"loan_id": "MISSING_LOAN"})
    assert missing.status_code == 404

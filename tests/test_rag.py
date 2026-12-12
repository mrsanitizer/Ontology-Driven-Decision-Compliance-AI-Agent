"""Unit tests for collections policy parsing, caching, and cosine-similarity RAG."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ontology.schema import (
    AccountContext,
    BorrowerFinancialMetrics,
    BorrowerOperationalContext,
    ChannelType,
    DelinquencyCohort,
    DisputeStatus,
    OperationalNote,
    RiskTier,
)
from rag.retriever import (
    DEFAULT_POLICY_PATH,
    PolicyRetriever,
    build_account_query,
    parse_policy_sections,
)


class KeywordFakeEmbedder:
    """Deterministic bag-of-concept embedder for unit-testing cosine RAG without API calls."""

    _TOPICS = (
        ("legal", "active_legal", "freeze_outreach", "attorney", "litigation"),
        ("pending_verification", "verification", "hold_for_verification", "audit"),
        ("current", "no_action", "grace", "early_stage", "16-30"),
        ("mid_stage", "payment_plan", "31-120", "restructuring"),
        ("calls_last_7d", "voice", "cap", "frequency", "sms", "email"),
        ("settlement", "settlement_eligible", "charged off", "90", "late_stage"),
        ("hardship", "critical", "escalate_human", "15,000", "propensity_to_pay"),
    )

    def __init__(self) -> None:
        self.doc_calls = 0
        self.query_calls = 0

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            float(sum(lowered.count(keyword) for keyword in group)) + 0.05
            for group in self._TOPICS
        ]
        return vec

    def embed_documents(
        self,
        texts: list[str],
        *,
        task_type: str | None = None,
        titles: list[str] | None = None,
    ) -> list[list[float]]:
        self.doc_calls += 1
        return [self._encode(text) for text in texts]

    def embed_query(
        self,
        text: str,
        *,
        task_type: str | None = None,
    ) -> list[float]:
        self.query_calls += 1
        return self._encode(text)


def _sample_account(
    *,
    dispute_status: DisputeStatus = DisputeStatus.NONE,
    days_past_due: int = 60,
    calls_last_7d: int = 1,
    preferred_channel: ChannelType = ChannelType.SMS,
    settlement_eligible: bool = False,
    has_hardship: bool = False,
    risk_tier: RiskTier = RiskTier.MEDIUM,
    loan_balance: float = 8000.0,
    propensity_to_pay: float = 0.55,
    note: str = "Borrower requested email follow-up.",
) -> AccountContext:
    cohort = (
        DelinquencyCohort.CURRENT
        if days_past_due == 0
        else DelinquencyCohort.EARLY_STAGE
        if days_past_due < 31
        else DelinquencyCohort.MID_STAGE
        if days_past_due < 90
        else DelinquencyCohort.CHARGE_OFF_OR_DEFAULT
    )
    return AccountContext(
        financial=BorrowerFinancialMetrics(
            loan_id="555001",
            loan_amnt=12000.0,
            loan_balance=loan_balance,
            term_months=36,
            int_rate=14.2,
            installment=411.0,
            annual_inc=65000.0,
            dti_ratio=19.0,
            fico_score=675.0,
            last_fico_score=630.0,
            delinq_2yrs=1,
            mths_since_last_delinq=8,
            loan_status="Charged Off" if days_past_due >= 180 else "Late (31-120 days)",
            grade="C",
            sub_grade="C3",
            purpose="debt_consolidation",
            addr_state="NY",
            home_ownership="RENT",
            has_hardship=has_hardship,
            has_debt_settlement=False,
            has_payment_plan=False,
            days_past_due=days_past_due,
            delinquency_cohort=cohort,
            propensity_to_pay=propensity_to_pay,
            risk_tier=risk_tier,
            settlement_eligible=settlement_eligible,
        ),
        operational=BorrowerOperationalContext(
            loan_id="555001",
            calls_last_7d=calls_last_7d,
            preferred_channel=preferred_channel,
            has_active_dispute=dispute_status != DisputeStatus.NONE,
            dispute_status=dispute_status,
            recent_notes=[
                OperationalNote(
                    timestamp="2026-12-01T09:00:00+00:00",
                    channel="SMS",
                    author="ops_agent",
                    note=note,
                )
            ],
        ),
    )


def test_parse_policy_sections_extracts_all_seven_sections() -> None:
    sections = parse_policy_sections(DEFAULT_POLICY_PATH)
    assert [s.section_id for s in sections] == ["§1", "§2", "§3", "§4", "§5", "§6", "§7"]
    assert "Legal Dispute Freeze" in sections[0].title
    assert "ACTIVE_LEGAL" in sections[0].body
    assert "CRITICAL" in sections[6].body


def test_parse_policy_sections_raises_on_missing_or_empty_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_policy_sections(tmp_path / "does_not_exist.md")

    bad_file = tmp_path / "empty.md"
    bad_file.write_text("# Just a title\nNo sections here.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No '## §N Title'"):
        parse_policy_sections(bad_file)


def test_disk_cache_reused_and_invalidated_on_policy_edit(tmp_path: Path) -> None:
    policy_copy = tmp_path / "policy.md"
    policy_copy.write_text(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    cache_file = tmp_path / "cache" / "policy_embeddings.npz"

    fake_a = KeywordFakeEmbedder()
    retriever_a = PolicyRetriever(policy_path=policy_copy, cache_path=cache_file, embedder=fake_a)
    retriever_a.warm_cache()
    assert fake_a.doc_calls == 1
    assert cache_file.exists()

    # Second retriever with same policy + model loads directly from .npz without calling embed_documents
    fake_b = KeywordFakeEmbedder()
    retriever_b = PolicyRetriever(policy_path=policy_copy, cache_path=cache_file, embedder=fake_b)
    citations = retriever_b.retrieve("ACTIVE_LEGAL cease outreach litigation attorney", top_k=2)
    assert fake_b.doc_calls == 0
    assert fake_b.query_calls == 1
    assert len(citations) == 2
    assert citations[0].section_id == "§1"
    assert citations[0].similarity_score >= citations[1].similarity_score

    # Editing policy invalidates SHA-256 hash and forces re-embedding
    policy_copy.write_text(
        policy_copy.read_text(encoding="utf-8") + "\nAdditional compliance addendum.\n",
        encoding="utf-8",
    )
    fake_c = KeywordFakeEmbedder()
    retriever_c = PolicyRetriever(policy_path=policy_copy, cache_path=cache_file, embedder=fake_c)
    retriever_c.retrieve("weekly voice call cap calls_last_7d", top_k=3)
    assert fake_c.doc_calls == 1


def test_disk_cache_invalidated_on_model_change(tmp_path: Path) -> None:
    cache_file = tmp_path / "policy_embeddings.npz"
    fake_1 = KeywordFakeEmbedder()
    PolicyRetriever(
        cache_path=cache_file, model_name="gemini-embedding-001", embedder=fake_1
    ).warm_cache()
    assert fake_1.doc_calls == 1

    fake_2 = KeywordFakeEmbedder()
    PolicyRetriever(
        cache_path=cache_file, model_name="other-embedding-model", embedder=fake_2
    ).warm_cache()
    assert fake_2.doc_calls == 1


def test_cosine_scores_bounded_and_top_k_respected(tmp_path: Path) -> None:
    retriever = PolicyRetriever(
        cache_path=tmp_path / "cache.npz",
        embedder=KeywordFakeEmbedder(),
    )
    results = retriever.retrieve("settlement_eligible charged off 90 days_past_due", top_k=3)
    assert len(results) == 3
    assert results[0].section_id == "§6"
    for item in results:
        assert 0.0 <= item.similarity_score <= 1.0
    assert results[0].similarity_score >= results[1].similarity_score >= results[2].similarity_score


def test_retrieve_for_account_builds_rich_query_and_matches_relevant_section(tmp_path: Path) -> None:
    retriever = PolicyRetriever(
        cache_path=tmp_path / "cache.npz",
        embedder=KeywordFakeEmbedder(),
    )

    legal_acct = _sample_account(
        dispute_status=DisputeStatus.ACTIVE_LEGAL,
        note="Attorney notice submitted requesting cease communication.",
    )
    assert "ACTIVE_LEGAL" in build_account_query(legal_acct)
    legal_hits = retriever.retrieve_for_account(legal_acct, top_k=2)
    assert legal_hits[0].section_id == "§1"

    hardship_acct = _sample_account(
        days_past_due=120,
        has_hardship=True,
        risk_tier=RiskTier.CRITICAL,
        loan_balance=22000.0,
        propensity_to_pay=0.22,
        note="Borrower requested hardship review due to medical leave.",
    )
    hardship_hits = retriever.retrieve_for_account(hardship_acct, top_k=3)
    assert hardship_hits[0].section_id == "§7"


def test_retrieve_rejects_invalid_inputs(tmp_path: Path) -> None:
    retriever = PolicyRetriever(
        cache_path=tmp_path / "cache.npz",
        embedder=KeywordFakeEmbedder(),
    )
    with pytest.raises(ValueError, match="top_k must be positive"):
        retriever.retrieve("legal dispute", top_k=0)
    with pytest.raises(ValueError, match="query must not be empty"):
        retriever.retrieve("   ", top_k=3)
    with pytest.raises(ValueError, match="dimension"):
        # Force dimension mismatch check with a tiny matrix
        retriever._matrix = np.ones((7, 4), dtype=np.float32)
        retriever.retrieve("legal dispute", top_k=2)

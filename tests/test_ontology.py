"""Unit tests for domain ontology Pydantic models and deterministic guardrails."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ontology.schema import (
    AccountContext,
    ActionType,
    BorrowerFinancialMetrics,
    BorrowerOperationalContext,
    ChannelType,
    DelinquencyCohort,
    DisputeStatus,
    GuardrailRule,
    OperationalNote,
    PolicyCitation,
    ProposedDecision,
    RiskTier,
    apply_ontology_guardrails,
)


def _make_financial(**overrides: object) -> BorrowerFinancialMetrics:
    base: dict[str, object] = {
        "loan_id": "100001",
        "loan_amnt": 15000.0,
        "loan_balance": 10000.0,
        "term_months": 36,
        "int_rate": 13.5,
        "installment": 509.0,
        "annual_inc": 68000.0,
        "dti_ratio": 18.5,
        "fico_score": 682.0,
        "last_fico_score": 640.0,
        "delinq_2yrs": 1,
        "mths_since_last_delinq": 12,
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
        "delinquency_cohort": DelinquencyCohort.MID_STAGE,
        "propensity_to_pay": 0.55,
        "risk_tier": RiskTier.MEDIUM,
        "settlement_eligible": False,
    }
    base.update(overrides)
    return BorrowerFinancialMetrics(**base)


def _make_operational(**overrides: object) -> BorrowerOperationalContext:
    base: dict[str, object] = {
        "loan_id": "100001",
        "calls_last_7d": 1,
        "preferred_channel": ChannelType.SMS,
        "has_active_dispute": False,
        "dispute_status": DisputeStatus.NONE,
        "recent_notes": [
            OperationalNote(
                timestamp="2026-12-01T10:00:00+00:00",
                channel="SMS",
                author="system_dialer",
                note="Reminder delivered.",
            )
        ],
    }
    base.update(overrides)
    return BorrowerOperationalContext(**base)


def _make_account(
    fin_overrides: dict[str, object] | None = None,
    op_overrides: dict[str, object] | None = None,
) -> AccountContext:
    return AccountContext(
        financial=_make_financial(**(fin_overrides or {})),
        operational=_make_operational(**(op_overrides or {})),
    )


def _make_proposal(**overrides: object) -> ProposedDecision:
    base: dict[str, object] = {
        "recommended_action": ActionType.SEND_REMINDER,
        "recommended_channel": ChannelType.SMS,
        "rationale": "Mid-stage delinquency reminder per §3.",
        "cited_policy_sections": ["§3"],
        "confidence": 0.88,
        "requires_human_review": False,
    }
    base.update(overrides)
    return ProposedDecision(**base)


def test_account_context_rejects_mismatched_loan_ids() -> None:
    with pytest.raises(ValidationError, match="Mismatched loan_id"):
        AccountContext(
            financial=_make_financial(loan_id="100001"),
            operational=_make_operational(loan_id="999999"),
        )


def test_account_context_ignores_extra_db_metadata_fields() -> None:
    fin = BorrowerFinancialMetrics(
        loan_id="100001",
        loan_amnt=10000.0,
        loan_balance=5000.0,
        term_months=36,
        int_rate=12.0,
        installment=332.0,
        annual_inc=60000.0,
        dti_ratio=15.0,
        fico_score=690.0,
        last_fico_score=660.0,
        delinq_2yrs=0,
        mths_since_last_delinq=999,
        loan_status="In Grace Period",
        grade="B",
        sub_grade="B3",
        purpose="credit_card",
        addr_state="TX",
        home_ownership="MORTGAGE",
        days_past_due=10,
        delinquency_cohort=DelinquencyCohort.EARLY_STAGE,
        propensity_to_pay=0.72,
        risk_tier=RiskTier.LOW,
        settlement_eligible=False,
        _gold_processed_at="2026-12-10T00:00:00Z",  # type: ignore[call-arg]
    )
    assert fin.loan_id == "100001"


def test_compliant_proposal_passes_without_guardrail_trigger() -> None:
    account = _make_account()
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_PAYMENT_PLAN,
        recommended_channel=ChannelType.EMAIL,
    )
    citation = PolicyCitation(
        section_id="§3",
        title="Mid-Stage Delinquency Workouts",
        excerpt="Offer structured payment plans between 31 and 89 DPD.",
        similarity_score=0.91,
    )

    decision = apply_ontology_guardrails(account, proposed, [citation])

    assert decision.guardrail_triggered is False
    assert decision.triggered_rules == []
    assert decision.final_action == ActionType.OFFER_PAYMENT_PLAN
    assert decision.final_channel == ChannelType.EMAIL
    assert decision.escalated_to_human is False
    assert decision.escalation_reason is None
    assert len(decision.cited_policies) == 1


def test_rule1_active_legal_dispute_freezes_outreach_and_escalates() -> None:
    account = _make_account(
        fin_overrides={"days_past_due": 120, "settlement_eligible": True},
        op_overrides={
            "has_active_dispute": True,
            "dispute_status": DisputeStatus.ACTIVE_LEGAL,
            "calls_last_7d": 5,
        },
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.VOICE,
        requires_human_review=False,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.LEGAL_DISPUTE_FREEZE]
    assert decision.final_action == ActionType.FREEZE_OUTREACH
    assert decision.final_channel == ChannelType.NONE
    assert decision.escalated_to_human is True
    assert "ACTIVE_LEGAL" in (decision.escalation_reason or "")


def test_rule1_compliant_legal_freeze_does_not_flag_override() -> None:
    account = _make_account(
        op_overrides={
            "has_active_dispute": True,
            "dispute_status": DisputeStatus.ACTIVE_LEGAL,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.FREEZE_OUTREACH,
        recommended_channel=ChannelType.NONE,
        requires_human_review=True,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is False
    assert decision.triggered_rules == []
    assert decision.final_action == ActionType.FREEZE_OUTREACH
    assert decision.final_channel == ChannelType.NONE
    assert decision.escalated_to_human is True


def test_rule2_pending_verification_holds_settlement_and_voice() -> None:
    account = _make_account(
        fin_overrides={"days_past_due": 120, "settlement_eligible": True},
        op_overrides={
            "has_active_dispute": True,
            "dispute_status": DisputeStatus.PENDING_VERIFICATION,
        },
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.VOICE,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.PENDING_DISPUTE_HOLD]
    assert decision.final_action == ActionType.HOLD_FOR_VERIFICATION
    assert decision.final_channel == ChannelType.NONE
    assert decision.escalated_to_human is False


@pytest.mark.parametrize(
    ("preferred_channel", "expected_channel"),
    [
        (ChannelType.EMAIL, ChannelType.EMAIL),
        (ChannelType.SMS, ChannelType.SMS),
        (ChannelType.VOICE, ChannelType.SMS),
    ],
)
def test_rule3_weekly_voice_cap_downgrades_voice_channel(
    preferred_channel: ChannelType, expected_channel: ChannelType
) -> None:
    account = _make_account(
        op_overrides={"calls_last_7d": 3, "preferred_channel": preferred_channel}
    )
    proposed = _make_proposal(
        recommended_action=ActionType.SEND_REMINDER,
        recommended_channel=ChannelType.VOICE,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.WEEKLY_VOICE_CAP]
    assert decision.final_action == ActionType.SEND_REMINDER
    assert decision.final_channel == expected_channel


def test_rule3_voice_allowed_below_cap() -> None:
    account = _make_account(
        op_overrides={"calls_last_7d": 2, "preferred_channel": ChannelType.VOICE}
    )
    proposed = _make_proposal(
        recommended_action=ActionType.SEND_REMINDER,
        recommended_channel=ChannelType.VOICE,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is False
    assert decision.final_channel == ChannelType.VOICE


def test_rule4_settlement_rejected_when_dpd_below_90() -> None:
    account = _make_account(
        fin_overrides={
            "days_past_due": 60,
            "loan_balance": 5000.0,
            "settlement_eligible": False,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.EMAIL,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.SETTLEMENT_ELIGIBILITY]
    assert decision.final_action == ActionType.OFFER_PAYMENT_PLAN
    assert decision.final_channel == ChannelType.EMAIL


def test_rule4_settlement_rejected_when_balance_below_1000() -> None:
    account = _make_account(
        fin_overrides={
            "days_past_due": 120,
            "loan_balance": 850.0,
            "delinquency_cohort": DelinquencyCohort.LATE_STAGE,
            "settlement_eligible": False,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.SMS,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.SETTLEMENT_ELIGIBILITY]
    assert decision.final_action == ActionType.OFFER_PAYMENT_PLAN


def test_rule4_settlement_downgrades_grace_period_to_reminder() -> None:
    account = _make_account(
        fin_overrides={
            "days_past_due": 10,
            "loan_status": "In Grace Period",
            "delinquency_cohort": DelinquencyCohort.EARLY_STAGE,
            "loan_balance": 6000.0,
            "settlement_eligible": False,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.SMS,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.triggered_rules == [GuardrailRule.SETTLEMENT_ELIGIBILITY]
    assert decision.final_action == ActionType.SEND_REMINDER


def test_rule5_current_account_blocks_outreach() -> None:
    account = _make_account(
        fin_overrides={
            "loan_status": "Current",
            "days_past_due": 0,
            "delinquency_cohort": DelinquencyCohort.CURRENT,
            "risk_tier": RiskTier.LOW,
            "propensity_to_pay": 0.85,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.SEND_REMINDER,
        recommended_channel=ChannelType.EMAIL,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.CURRENT_ACCOUNT_GUARD]
    assert decision.final_action == ActionType.NO_ACTION
    assert decision.final_channel == ChannelType.NONE


def test_rule6_critical_high_balance_low_ptp_escalates_to_human() -> None:
    account = _make_account(
        fin_overrides={
            "days_past_due": 180,
            "loan_status": "Charged Off",
            "delinquency_cohort": DelinquencyCohort.CHARGE_OFF_OR_DEFAULT,
            "risk_tier": RiskTier.CRITICAL,
            "loan_balance": 15000.0,
            "propensity_to_pay": 0.34,
            "settlement_eligible": True,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.SMS,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.CRITICAL_RISK_ESCALATION]
    assert decision.final_action == ActionType.ESCALATE_HUMAN
    assert decision.final_channel == ChannelType.NONE
    assert decision.escalated_to_human is True


def test_rule6_hardship_with_90_dpd_escalates_to_human() -> None:
    account = _make_account(
        fin_overrides={
            "has_hardship": True,
            "days_past_due": 90,
            "risk_tier": RiskTier.HIGH,
            "loan_balance": 4500.0,
            "propensity_to_pay": 0.55,
            "settlement_eligible": True,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_PAYMENT_PLAN,
        recommended_channel=ChannelType.EMAIL,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [GuardrailRule.CRITICAL_RISK_ESCALATION]
    assert decision.final_action == ActionType.ESCALATE_HUMAN
    assert decision.final_channel == ChannelType.NONE
    assert decision.escalated_to_human is True


def test_rule6_boundary_values_do_not_false_trigger() -> None:
    account = _make_account(
        fin_overrides={
            "days_past_due": 180,
            "risk_tier": RiskTier.CRITICAL,
            "loan_balance": 15000.0,
            "propensity_to_pay": 0.35,  # threshold is strictly < 0.35
            "has_hardship": False,
            "settlement_eligible": True,
        }
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.SMS,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is False
    assert decision.escalated_to_human is False
    assert decision.final_action == ActionType.OFFER_SETTLEMENT


def test_multiple_rules_stack_settlement_and_voice_cap() -> None:
    account = _make_account(
        fin_overrides={
            "days_past_due": 45,
            "loan_balance": 7000.0,
            "settlement_eligible": False,
        },
        op_overrides={"calls_last_7d": 4, "preferred_channel": ChannelType.SMS},
    )
    proposed = _make_proposal(
        recommended_action=ActionType.OFFER_SETTLEMENT,
        recommended_channel=ChannelType.VOICE,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [
        GuardrailRule.SETTLEMENT_ELIGIBILITY,
        GuardrailRule.WEEKLY_VOICE_CAP,
    ]
    assert decision.final_action == ActionType.OFFER_PAYMENT_PLAN
    assert decision.final_channel == ChannelType.SMS


def test_pending_dispute_combined_with_critical_escalation_keeps_hold_and_escalates() -> None:
    account = _make_account(
        fin_overrides={
            "has_hardship": True,
            "days_past_due": 120,
            "risk_tier": RiskTier.HIGH,
        },
        op_overrides={
            "has_active_dispute": True,
            "dispute_status": DisputeStatus.PENDING_VERIFICATION,
        },
    )
    proposed = _make_proposal(
        recommended_action=ActionType.SEND_REMINDER,
        recommended_channel=ChannelType.VOICE,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.triggered_rules == [
        GuardrailRule.PENDING_DISPUTE_HOLD,
        GuardrailRule.CRITICAL_RISK_ESCALATION,
    ]
    assert decision.final_action == ActionType.HOLD_FOR_VERIFICATION
    assert decision.final_channel == ChannelType.NONE
    assert decision.escalated_to_human is True


def test_outbound_missing_channel_falls_back_safely_under_voice_cap() -> None:
    account = _make_account(
        op_overrides={"calls_last_7d": 4, "preferred_channel": ChannelType.VOICE}
    )
    proposed = _make_proposal(
        recommended_action=ActionType.SEND_REMINDER,
        recommended_channel=ChannelType.NONE,
    )

    decision = apply_ontology_guardrails(account, proposed)

    assert decision.guardrail_triggered is True
    assert decision.final_action == ActionType.SEND_REMINDER
    assert decision.final_channel == ChannelType.SMS

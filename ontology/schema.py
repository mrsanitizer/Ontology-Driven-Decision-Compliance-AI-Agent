"""Domain ontology vocabularies, Pydantic entities, and deterministic guardrails."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Deterministic compliance & escalation thresholds
WEEKLY_CALL_CAP = 3
SETTLEMENT_MIN_DPD = 90
SETTLEMENT_MIN_BALANCE = 1000.0
CRITICAL_ESCALATION_MIN_BALANCE = 15000.0
CRITICAL_ESCALATION_MAX_PTP = 0.35
HARDSHIP_ESCALATION_MIN_DPD = 90
PAYMENT_PLAN_MIN_DPD = 16


class ActionType(str, Enum):
    """Permitted Next-Best-Action decisions for consumer loan servicing."""

    NO_ACTION = "NO_ACTION"
    SEND_REMINDER = "SEND_REMINDER"
    OFFER_PAYMENT_PLAN = "OFFER_PAYMENT_PLAN"
    OFFER_SETTLEMENT = "OFFER_SETTLEMENT"
    HOLD_FOR_VERIFICATION = "HOLD_FOR_VERIFICATION"
    FREEZE_OUTREACH = "FREEZE_OUTREACH"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"


class ChannelType(str, Enum):
    """Permitted communication channels for borrower outreach."""

    VOICE = "VOICE"
    SMS = "SMS"
    EMAIL = "EMAIL"
    NONE = "NONE"


class DisputeStatus(str, Enum):
    """Operational dispute lifecycle state from MongoDB."""

    NONE = "NONE"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    ACTIVE_LEGAL = "ACTIVE_LEGAL"


class DelinquencyCohort(str, Enum):
    """Gold-layer servicing delinquency segmentation."""

    CURRENT = "CURRENT"
    EARLY_STAGE = "EARLY_STAGE"
    MID_STAGE = "MID_STAGE"
    LATE_STAGE = "LATE_STAGE"
    CHARGE_OFF_OR_DEFAULT = "CHARGE_OFF_OR_DEFAULT"


class RiskTier(str, Enum):
    """Composite borrower risk classification from the Gold layer."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class GuardrailRule(str, Enum):
    """Identifier for deterministic compliance rules enforced over LLM output."""

    LEGAL_DISPUTE_FREEZE = "LEGAL_DISPUTE_FREEZE"
    PENDING_DISPUTE_HOLD = "PENDING_DISPUTE_HOLD"
    WEEKLY_VOICE_CAP = "WEEKLY_VOICE_CAP"
    SETTLEMENT_ELIGIBILITY = "SETTLEMENT_ELIGIBILITY"
    CURRENT_ACCOUNT_GUARD = "CURRENT_ACCOUNT_GUARD"
    CRITICAL_RISK_ESCALATION = "CRITICAL_RISK_ESCALATION"


OUTBOUND_ACTIONS: frozenset[ActionType] = frozenset(
    {
        ActionType.SEND_REMINDER,
        ActionType.OFFER_PAYMENT_PLAN,
        ActionType.OFFER_SETTLEMENT,
    }
)

NON_OUTBOUND_ACTIONS: frozenset[ActionType] = frozenset(
    {
        ActionType.NO_ACTION,
        ActionType.HOLD_FOR_VERIFICATION,
        ActionType.FREEZE_OUTREACH,
        ActionType.ESCALATE_HUMAN,
    }
)


class BorrowerFinancialMetrics(BaseModel):
    """Structured borrower financial record queried from DuckDB Gold Parquet."""

    model_config = ConfigDict(extra="ignore")

    loan_id: str = Field(min_length=1)
    loan_amnt: float = Field(ge=0.0)
    loan_balance: float = Field(ge=0.0)
    term_months: int = Field(gt=0)
    int_rate: float = Field(ge=0.0)
    installment: float = Field(ge=0.0)
    annual_inc: float = Field(ge=0.0)
    dti_ratio: float = Field(ge=0.0)
    fico_score: float = Field(ge=0.0)
    last_fico_score: float = Field(ge=0.0)
    delinq_2yrs: int = Field(ge=0)
    mths_since_last_delinq: int = Field(ge=0)
    loan_status: str = Field(min_length=1)
    grade: str = Field(min_length=1)
    sub_grade: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    addr_state: str = Field(min_length=1)
    home_ownership: str = Field(min_length=1)
    has_hardship: bool = False
    has_debt_settlement: bool = False
    has_payment_plan: bool = False
    days_past_due: int = Field(ge=0)
    delinquency_cohort: DelinquencyCohort
    propensity_to_pay: float = Field(ge=0.0, le=1.0)
    risk_tier: RiskTier
    settlement_eligible: bool


class OperationalNote(BaseModel):
    """Semi-structured interaction note stored inside MongoDB borrower_ops."""

    model_config = ConfigDict(extra="ignore")

    timestamp: str
    channel: str
    author: str
    note: str


class BorrowerOperationalContext(BaseModel):
    """Semi-structured outreach and dispute state queried from MongoDB."""

    model_config = ConfigDict(extra="ignore")

    loan_id: str = Field(min_length=1)
    calls_last_7d: int = Field(ge=0)
    preferred_channel: ChannelType
    has_active_dispute: bool = False
    dispute_status: DisputeStatus = DisputeStatus.NONE
    recent_notes: list[OperationalNote] = Field(default_factory=list)
    seeded_at: str | None = None


class AccountContext(BaseModel):
    """Unified account state joining DuckDB financial metrics and MongoDB ops context."""

    financial: BorrowerFinancialMetrics
    operational: BorrowerOperationalContext

    @model_validator(mode="after")
    def _validate_matching_loan_id(self) -> AccountContext:
        if self.financial.loan_id != self.operational.loan_id:
            raise ValueError(
                f"Mismatched loan_id between financial ({self.financial.loan_id}) "
                f"and operational ({self.operational.loan_id}) contexts."
            )
        return self


class PolicyCitation(BaseModel):
    """Collections policy chunk retrieved via semantic similarity."""

    section_id: str = Field(description="Policy section identifier, e.g. '§1'.")
    title: str = Field(description="Heading of the cited policy section.")
    excerpt: str = Field(description="Relevant excerpt from the policy document.")
    similarity_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized cosine similarity score in [0, 1].",
    )


class ProposedDecision(BaseModel):
    """Structured Next-Best-Action recommendation produced by the LLM before guardrails."""

    recommended_action: ActionType = Field(
        description="Constrained servicing action from ActionType."
    )
    recommended_channel: ChannelType = Field(
        description="Constrained outreach channel from ChannelType."
    )
    rationale: str = Field(
        min_length=1,
        description="Concise justification grounded in borrower metrics, notes, and policy.",
    )
    cited_policy_sections: list[str] = Field(
        default_factory=list,
        description="Policy section IDs referenced (e.g. ['§1', '§3']).",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence score between 0.0 and 1.0.",
    )
    requires_human_review: bool = Field(
        default=False,
        description="Whether the LLM flagged the case for human specialist review.",
    )


class FinalComplianceDecision(BaseModel):
    """Auditable decision output after deterministic ontology enforcement."""

    loan_id: str
    final_action: ActionType
    final_channel: ChannelType
    proposed_action: ActionType
    proposed_channel: ChannelType
    guardrail_triggered: bool
    triggered_rules: list[GuardrailRule] = Field(default_factory=list)
    override_reasons: list[str] = Field(default_factory=list)
    escalated_to_human: bool
    escalation_reason: str | None = None
    rationale: str
    cited_policies: list[PolicyCitation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    decided_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def _append_rule(
    rules: list[GuardrailRule],
    reasons: list[str],
    rule: GuardrailRule,
    reason: str,
) -> None:
    """Append a rule identifier and reason without duplicating the rule."""
    if rule not in rules:
        rules.append(rule)
    reasons.append(reason)


def _downgrade_voice_channel(preferred_channel: ChannelType) -> ChannelType:
    """Downgrade blocked VOICE outreach to EMAIL (if preferred) or SMS."""
    if preferred_channel == ChannelType.EMAIL:
        return ChannelType.EMAIL
    return ChannelType.SMS


def _resolve_outbound_channel(op: BorrowerOperationalContext) -> ChannelType:
    """Choose a valid non-NONE outbound channel respecting the weekly call cap."""
    preferred = op.preferred_channel
    if preferred == ChannelType.NONE:
        return ChannelType.SMS
    if preferred == ChannelType.VOICE and op.calls_last_7d >= WEEKLY_CALL_CAP:
        return ChannelType.SMS
    return preferred


def apply_ontology_guardrails(
    account: AccountContext,
    proposed: ProposedDecision,
    cited_policies: list[PolicyCitation] | None = None,
) -> FinalComplianceDecision:
    """Enforce deterministic domain ontology rules over an LLM-proposed decision.

    Rule precedence:
    1. LEGAL_DISPUTE_FREEZE (terminates outbound evaluation)
    2. PENDING_DISPUTE_HOLD (halts settlement/voice/outbound outreach)
    3. CURRENT_ACCOUNT_GUARD (blocks collections outreach on DPD == 0)
    4. Outbound eligibility & frequency checks:
       - SETTLEMENT_ELIGIBILITY (requires DPD >= 90 & balance >= $1,000)
       - WEEKLY_VOICE_CAP (downgrades VOICE when calls_last_7d >= 3)
    5. CRITICAL_RISK_ESCALATION (routes high-balance critical or DPD>=90 hardship cases)
    """
    fin = account.financial
    op = account.operational
    policies = list(cited_policies or [])

    action = proposed.recommended_action
    channel = proposed.recommended_channel
    escalated = proposed.requires_human_review
    triggered_rules: list[GuardrailRule] = []
    override_reasons: list[str] = []
    escalation_reasons: list[str] = []

    if escalated:
        escalation_reasons.append("LLM flagged requires_human_review.")

    # Rule 1: Statutory outreach freeze on active legal disputes
    if op.dispute_status == DisputeStatus.ACTIVE_LEGAL:
        needs_override = (
            action != ActionType.FREEZE_OUTREACH
            or channel != ChannelType.NONE
            or not escalated
        )
        action = ActionType.FREEZE_OUTREACH
        channel = ChannelType.NONE
        escalated = True
        legal_msg = (
            "Active legal dispute (ACTIVE_LEGAL) requires FREEZE_OUTREACH on channel NONE "
            "and mandatory legal/compliance escalation."
        )
        escalation_reasons.append(legal_msg)
        if needs_override:
            _append_rule(
                triggered_rules,
                override_reasons,
                GuardrailRule.LEGAL_DISPUTE_FREEZE,
                legal_msg,
            )

        return FinalComplianceDecision(
            loan_id=fin.loan_id,
            final_action=action,
            final_channel=channel,
            proposed_action=proposed.recommended_action,
            proposed_channel=proposed.recommended_channel,
            guardrail_triggered=needs_override,
            triggered_rules=triggered_rules,
            override_reasons=override_reasons,
            escalated_to_human=True,
            escalation_reason=" | ".join(dict.fromkeys(escalation_reasons)),
            rationale=proposed.rationale,
            cited_policies=policies,
            confidence=proposed.confidence,
        )

    # Rule 2: Hold outreach while a dispute is pending verification
    pending_dispute = op.dispute_status == DisputeStatus.PENDING_VERIFICATION or (
        op.has_active_dispute and op.dispute_status == DisputeStatus.NONE
    )
    if pending_dispute:
        needs_hold_override = (
            action != ActionType.HOLD_FOR_VERIFICATION or channel != ChannelType.NONE
        )
        if needs_hold_override:
            _append_rule(
                triggered_rules,
                override_reasons,
                GuardrailRule.PENDING_DISPUTE_HOLD,
                (
                    f"Dispute status {op.dispute_status.value} blocks "
                    f"{action.value}/{channel.value}; routed to HOLD_FOR_VERIFICATION (NONE)."
                ),
            )
        action = ActionType.HOLD_FOR_VERIFICATION
        channel = ChannelType.NONE

    # Rule 5: Prevent collections outreach on Current (DPD == 0) accounts
    elif fin.days_past_due == 0:
        if action != ActionType.NO_ACTION or channel != ChannelType.NONE:
            _append_rule(
                triggered_rules,
                override_reasons,
                GuardrailRule.CURRENT_ACCOUNT_GUARD,
                (
                    f"Account has days_past_due=0 ({fin.loan_status}); blocked "
                    f"{action.value}/{channel.value} and forced NO_ACTION (NONE)."
                ),
            )
        action = ActionType.NO_ACTION
        channel = ChannelType.NONE

    # Outbound policy checks for active delinquent accounts without a dispute hold
    else:
        # Rule 4: Settlement eligibility guard (DPD >= 90 and balance >= $1,000)
        if action == ActionType.OFFER_SETTLEMENT and (
            fin.days_past_due < SETTLEMENT_MIN_DPD
            or fin.loan_balance < SETTLEMENT_MIN_BALANCE
            or not fin.settlement_eligible
        ):
            downgraded_action = (
                ActionType.OFFER_PAYMENT_PLAN
                if fin.days_past_due >= PAYMENT_PLAN_MIN_DPD
                else ActionType.SEND_REMINDER
            )
            _append_rule(
                triggered_rules,
                override_reasons,
                GuardrailRule.SETTLEMENT_ELIGIBILITY,
                (
                    f"Account is ineligible for OFFER_SETTLEMENT "
                    f"(days_past_due={fin.days_past_due}, loan_balance=${fin.loan_balance:.2f}, "
                    f"settlement_eligible={fin.settlement_eligible}); downgraded to "
                    f"{downgraded_action.value}."
                ),
            )
            action = downgraded_action

        # Normalize action/channel coherence before channel-cap enforcement
        if action in NON_OUTBOUND_ACTIONS and channel != ChannelType.NONE:
            override_reasons.append(
                f"Normalized channel {channel.value} -> NONE for non-outbound action {action.value}."
            )
            channel = ChannelType.NONE
        elif action in OUTBOUND_ACTIONS and channel == ChannelType.NONE:
            resolved = _resolve_outbound_channel(op)
            override_reasons.append(
                f"Normalized missing channel NONE -> {resolved.value} for outbound action {action.value}."
            )
            channel = resolved

        # Rule 3: Weekly 7-day VOICE outreach cap
        if (
            action in OUTBOUND_ACTIONS
            and channel == ChannelType.VOICE
            and op.calls_last_7d >= WEEKLY_CALL_CAP
        ):
            downgraded_channel = _downgrade_voice_channel(op.preferred_channel)
            _append_rule(
                triggered_rules,
                override_reasons,
                GuardrailRule.WEEKLY_VOICE_CAP,
                (
                    f"Borrower reached weekly VOICE cap (calls_last_7d={op.calls_last_7d} >= "
                    f"{WEEKLY_CALL_CAP}); downgraded channel from VOICE to {downgraded_channel.value}."
                ),
            )
            channel = downgraded_channel

    # Rule 6: Critical risk or severe hardship escalation
    branch_critical = (
        fin.risk_tier == RiskTier.CRITICAL
        and fin.loan_balance >= CRITICAL_ESCALATION_MIN_BALANCE
        and fin.propensity_to_pay < CRITICAL_ESCALATION_MAX_PTP
    )
    branch_hardship = (
        fin.has_hardship and fin.days_past_due >= HARDSHIP_ESCALATION_MIN_DPD
    )
    if branch_critical or branch_hardship:
        crit_reasons: list[str] = []
        if branch_critical:
            crit_reasons.append(
                f"CRITICAL risk tier with high balance (${fin.loan_balance:.2f} >= "
                f"${CRITICAL_ESCALATION_MIN_BALANCE:.0f}) and low propensity_to_pay "
                f"({fin.propensity_to_pay:.4f} < {CRITICAL_ESCALATION_MAX_PTP})"
            )
        if branch_hardship:
            crit_reasons.append(
                f"Active hardship with severe delinquency (days_past_due={fin.days_past_due} >= "
                f"{HARDSHIP_ESCALATION_MIN_DPD})"
            )
        escalation_msg = "; ".join(crit_reasons) + "."
        escalation_reasons.append(escalation_msg)

        # Preserve HOLD_FOR_VERIFICATION when a pending dispute also exists
        target_action = (
            ActionType.HOLD_FOR_VERIFICATION
            if pending_dispute
            else ActionType.ESCALATE_HUMAN
        )
        needs_esc_override = (
            action != target_action
            or channel != ChannelType.NONE
            or not proposed.requires_human_review
        )
        action = target_action
        channel = ChannelType.NONE
        escalated = True
        if needs_esc_override:
            _append_rule(
                triggered_rules,
                override_reasons,
                GuardrailRule.CRITICAL_RISK_ESCALATION,
                f"Escalated to human specialist: {escalation_msg}",
            )

    if action == ActionType.ESCALATE_HUMAN:
        escalated = True
        channel = ChannelType.NONE
        if not escalation_reasons:
            escalation_reasons.append("Action routed to ESCALATE_HUMAN.")

    guardrail_triggered = bool(
        triggered_rules
        or action != proposed.recommended_action
        or channel != proposed.recommended_channel
        or (escalated and not proposed.requires_human_review)
    )

    return FinalComplianceDecision(
        loan_id=fin.loan_id,
        final_action=action,
        final_channel=channel,
        proposed_action=proposed.recommended_action,
        proposed_channel=proposed.recommended_channel,
        guardrail_triggered=guardrail_triggered,
        triggered_rules=triggered_rules,
        override_reasons=override_reasons,
        escalated_to_human=escalated,
        escalation_reason=" | ".join(dict.fromkeys(escalation_reasons))
        if escalated
        else None,
        rationale=proposed.rationale,
        cited_policies=policies,
        confidence=proposed.confidence,
    )

# Consumer Loan Servicing & Collections Policy Manual

This manual defines the authoritative servicing, outreach, workout, and compliance rules governing consumer installment loans. Every automated recommendation produced by the AI servicing agent must stay strictly grounded in these sections and pass deterministic domain ontology verification before execution.

---

## §1 Legal Dispute Freeze & Cease-Outreach Mandate
When an account carries `dispute_status = ACTIVE_LEGAL`, attorney representation, regulatory complaint, or active litigation notice, **all automated borrower outreach is strictly prohibited**.
- **Required Action & Channel:** Immediately issue `FREEZE_OUTREACH` with channel `NONE`.
- **Mandatory Escalation:** Route every `ACTIVE_LEGAL` account to human legal/compliance review (`escalated_to_human = True`, `requires_human_review = True`).
- **Override Precedence:** Statutory cease-and-desist obligations override all delinquency stages, settlement offers, payment plans, and channel preferences—even if the account is `Late (31-120 days)`, `Default`, or `Charged Off`.

---

## §2 Pending Dispute Verification & Account Holds
When an account shows `dispute_status = PENDING_VERIFICATION` (or `has_active_dispute = True` awaiting investigation), servicing teams must pause collection pressure while billing records, payment postings, or credit bureau reporting are audited.
- **Required Action & Channel:** Issue `HOLD_FOR_VERIFICATION` with channel `NONE`.
- **Prohibited Actions:** Do **not** offer settlements (`OFFER_SETTLEMENT`), initiate live outbound collection phone calls (`VOICE`), or send dunning reminders while verification is pending.
- **Exception Handling:** If a `PENDING_VERIFICATION` account simultaneously meets critical risk or severe hardship criteria (§7), maintain `HOLD_FOR_VERIFICATION` (`NONE`) while also flagging the account for human specialist review (`escalated_to_human = True`).

---

## §3 Performing Accounts & Early-Stage Delinquency Outreach
Servicing intensity must scale proportionally with `days_past_due` (DPD) and `delinquency_cohort`:
- **Current Accounts (`CURRENT`, `days_past_due = 0`):** Borrowers who are current on scheduled installments must never receive collections contact. Force `NO_ACTION` on channel `NONE`.
- **Grace Period (`EARLY_STAGE`, `In Grace Period`, ~1–15 DPD):** Use low-friction soft nudges (`SEND_REMINDER`) via the borrower's `preferred_channel` (`EMAIL` or `SMS` preferred over intrusive calling). Do not offer debt settlements.
- **Early Delinquency (`EARLY_STAGE`, `Late (16-30 days)`, 16–30 DPD):** Send a clear past-due reminder (`SEND_REMINDER`) or offer a short-term catch-up schedule (`OFFER_PAYMENT_PLAN`) when `propensity_to_pay` is moderate or recent notes cite temporary cashflow timing issues.

---

## §4 Mid-Stage Delinquency & Structured Payment Plans
Accounts in `MID_STAGE` delinquency (`Late (31-120 days)` with `31 <= days_past_due <= 89`) represent recoverable balances where early restructuring prevents charge-off.
- **Primary Workout Action:** Prioritize `OFFER_PAYMENT_PLAN` for borrowers showing willingness to engage or moderate/high `propensity_to_pay`, especially when prior `recent_notes` indicate partial payment intent or temporary income disruption.
- **Follow-Up Reminders:** Use `SEND_REMINDER` only when the borrower has not yet responded to initial digital outreach and `calls_last_7d` remains below policy limits.
- **Settlement Restriction:** Accounts with `days_past_due < 90` are **not eligible** for principal-reduction settlements (`OFFER_SETTLEMENT`). Any premature settlement proposal must be downgraded to `OFFER_PAYMENT_PLAN`.

---

## §5 Outreach Frequency Caps & Channel Selection
Harassment prevention and channel-consent rules govern every outbound action (`SEND_REMINDER`, `OFFER_PAYMENT_PLAN`, `OFFER_SETTLEMENT`):
- **7-Day Voice Call Cap:** Borrowers may receive **fewer than 3** outbound `VOICE` attempts in a rolling 7-day window. Once `calls_last_7d >= 3`, automated `VOICE` outreach is strictly blocked.
- **Deterministic Channel Fallback:** When `VOICE` is blocked by the weekly cap, downgrade outbound contact to `EMAIL` if `preferred_channel = EMAIL`; otherwise downgrade to `SMS`.
- **Digital-First Alignment:** Respect `preferred_channel` (`SMS` or `EMAIL`) whenever `calls_last_7d` is elevated or borrower notes express a preference for written/digital communication over phone calls. Never output channel `NONE` for an active outbound action.

---

## §6 Late-Stage Settlements & Charged-Off Account Recovery
Deeply delinquent accounts in `LATE_STAGE` (`days_past_due >= 90`) and `CHARGE_OFF_OR_DEFAULT` (`Default` or `Charged Off`) may qualify for structured lump-sum or discounted settlement offers when recovery probability declines.
- **Settlement Eligibility Gate:** `OFFER_SETTLEMENT` is permitted **only** when all three criteria hold:
  1. `days_past_due >= 90`,
  2. `loan_balance >= $1,000.00`, and
  3. `settlement_eligible = True` (and no active legal or pending dispute applies).
- **Small-Balance or Sub-90 DPD Accounts:** If `loan_balance < $1,000.00` or `days_past_due < 90`, `OFFER_SETTLEMENT` is disallowed; offer `OFFER_PAYMENT_PLAN` (`days_past_due >= 16`) or `SEND_REMINDER` (`days_past_due < 16`) instead.
- **High-Exposure Check:** Before sending an automated settlement on a `CRITICAL` risk account, verify exposure and propensity thresholds under §7.

---

## §7 Hardship Programs & Critical Risk Human Escalation
High-exposure accounts and borrowers experiencing documented financial hardship require specialist human judgment rather than purely automated workflows.
- **Critical Exposure Trigger:** Mandatory human escalation (`ESCALATE_HUMAN`, channel `NONE`, `escalated_to_human = True`) applies whenever `risk_tier = CRITICAL`, `loan_balance >= $15,000.00`, and `propensity_to_pay < 0.35`.
- **Severe Hardship Trigger:** Mandatory human escalation (`ESCALATE_HUMAN`, channel `NONE`, `escalated_to_human = True`) applies whenever `has_hardship = True` and `days_past_due >= 90`, ensuring dedicated hardship-modification specialists review forbearance or restructuring options.
- **Review Note:** If an active dispute (`PENDING_VERIFICATION` or `ACTIVE_LEGAL`) also applies, preserve the hold/freeze status while ensuring `escalated_to_human = True`.

# Domain Ontology & Deterministic Compliance Guardrails

This document tells the story of how our system puts **hard, auditable boundaries** around LLM recommendations—defining strict vocabularies, validating cross-database account state, and enforcing six deterministic compliance rules in [`ontology/schema.py`](../ontology/schema.py).

---

## The Story: *Why an LLM Alone Isn't Allowed to Run Loan Collections*

In Phase 1, we built a clean 5,000-account financial snapshot in DuckDB and paired it with operational outreach & dispute logs in MongoDB. Once an LLM enters the loop in Phase 4, it faces a classic fintech risk: **LLMs are probabilistic, whereas lending regulations are deterministic.**

Even with strong prompting and policy RAG, an LLM can still make a compliance mistake—for example:
- Calling a borrower who has already received 3+ phone calls in the past 7 days,
- Offering a debt settlement to a 45-day-delinquent borrower who isn't eligible, or
- Recommending outreach on an account with an active attorney/legal dispute.

Our solution splits decisioning into two strictly typed stages:
1. **`ProposedDecision`** *(probabilistic)*: What Gemini recommends using `.with_structured_output(ProposedDecision)`.
2. **`apply_ontology_guardrails()` → `FinalComplianceDecision`** *(deterministic)*: Pure Python/Pydantic compliance verification that inspects both the DuckDB financial state and MongoDB operational state, enforces every non-negotiable threshold, overrides unsafe proposals, and leaves an exact audit trail of every rule fired.

### Key Terms for First-Time Readers
- **Domain Ontology:** A strict dictionary of allowed terms (`Enum`s) and structured records (`BaseModel`s) plus hard business rules. Instead of letting an AI invent free-form labels like `"Call maybe"` or `"Phone"`, it must pick from an exact closed vocabulary (`ActionType`, `ChannelType`).
- **Pydantic Validation:** A Python library that checks data types and constraints at runtime (for example, failing immediately if `loan_id` differs between DuckDB and MongoDB, or if `propensity_to_pay` falls outside `[0.0, 1.0]`).
- **DPD (`days_past_due`):** Number of days a borrower is behind on payment (`0` means the loan is `Current`).
- **Propensity-to-Pay (`propensity_to_pay`):** A `0.05`–`0.95` score computed in the Gold ETL layer estimating how likely a borrower is to pay back voluntarily.
- **Guardrail Precedence:** The fixed order in which compliance rules run so high-priority legal protections (like freezing outreach during a lawsuit) always override lower-priority commercial logic (like payment plans).

---

## 1. Constrained Vocabularies (`Enum` Definitions)

Every categorical concept in the servicing domain is locked to a `str, Enum` vocabulary in [`ontology/schema.py`](../ontology/schema.py) so neither database rows nor LLM outputs can invent out-of-ontology labels:

| Enum Class | Permitted Values | Purpose |
| :--- | :--- | :--- |
| **`ActionType`** (`7`) | `NO_ACTION`, `SEND_REMINDER`, `OFFER_PAYMENT_PLAN`, `OFFER_SETTLEMENT`, `HOLD_FOR_VERIFICATION`, `FREEZE_OUTREACH`, `ESCALATE_HUMAN` | Closed vocabulary of allowable servicing decisions |
| **`ChannelType`** (`4`) | `VOICE`, `SMS`, `EMAIL`, `NONE` | Permitted borrower communication channels (`NONE` for freeze/hold/no-action/escalation) |
| **`DisputeStatus`** (`3`) | `NONE`, `PENDING_VERIFICATION`, `ACTIVE_LEGAL` | Operational dispute state stored in MongoDB `borrower_ops` |
| **`DelinquencyCohort`** (`5`) | `CURRENT`, `EARLY_STAGE`, `MID_STAGE`, `LATE_STAGE`, `CHARGE_OFF_OR_DEFAULT` | Gold Parquet delinquency segmentation |
| **`RiskTier`** (`4`) | `LOW`, `MEDIUM`, `HIGH`, `CRITICAL` | Gold Parquet composite borrower risk tier |
| **`GuardrailRule`** (`6`) | `LEGAL_DISPUTE_FREEZE`, `PENDING_DISPUTE_HOLD`, `WEEKLY_VOICE_CAP`, `SETTLEMENT_ELIGIBILITY`, `CURRENT_ACCOUNT_GUARD`, `CRITICAL_RISK_ESCALATION` | Audit identifiers recorded whenever the guardrail layer modifies or flags a proposal |

### Outbound vs. Non-Outbound Coherence
- **Outbound Actions (`OUTBOUND_ACTIONS`):** `SEND_REMINDER`, `OFFER_PAYMENT_PLAN`, `OFFER_SETTLEMENT` → require a non-`NONE` channel (`VOICE`, `SMS`, or `EMAIL`).
- **Non-Outbound Actions (`NON_OUTBOUND_ACTIONS`):** `NO_ACTION`, `HOLD_FOR_VERIFICATION`, `FREEZE_OUTREACH`, `ESCALATE_HUMAN` → force channel to `NONE`.

---

## 2. Entity & Decision Contracts (`BaseModel` Schemas)

| Model | Source / Owner | Key Fields & Constraints |
| :--- | :--- | :--- |
| **`BorrowerFinancialMetrics`** | DuckDB (`data/gold/borrower_metrics/*.parquet`) | `26` typed financial, credit, flag, and scoring fields (`loan_balance >= 0`, `term_months > 0`, `days_past_due >= 0`, `0 <= propensity_to_pay <= 1`); `extra="ignore"` ignores lineage timestamps like `_gold_processed_at` |
| **`OperationalNote`** | MongoDB (`borrower_ops.recent_notes[]`) | `timestamp`, `channel`, `author`, `note` |
| **`BorrowerOperationalContext`** | MongoDB (`borrower_ops`) | `loan_id`, `calls_last_7d >= 0`, `preferred_channel` (`ChannelType`), `has_active_dispute`, `dispute_status` (`DisputeStatus`), `recent_notes`, `seeded_at` (`extra="ignore"` skips Mongo `_id`) |
| **`AccountContext`** | Dual-DB Join | Combines `financial` + `operational`; enforces `@model_validator` asserting `financial.loan_id == operational.loan_id` |
| **`PolicyCitation`** | RAG Retriever (Phase 3) | `section_id`, `title`, `excerpt`, `similarity_score` (`[0.0, 1.0]`) |
| **`ProposedDecision`** | Gemini LLM (Phase 4) | `recommended_action`, `recommended_channel`, `rationale`, `cited_policy_sections`, `confidence` (`[0.0, 1.0]`), `requires_human_review` |
| **`FinalComplianceDecision`** | Guardrail Engine & Audit Log | `loan_id`, `final_action`, `final_channel`, `proposed_action`, `proposed_channel`, `guardrail_triggered`, `triggered_rules`, `override_reasons`, `escalated_to_human`, `escalation_reason`, `rationale`, `cited_policies`, `confidence`, `decided_at` |

### Cross-Store Schema Validation on Live Data
Validating all **5,000** joined Gold Parquet + MongoDB accounts against `AccountContext` passed `5,000 / 5,000` records (`0` errors) and established the exact baseline rule populations in our synthetic/sampled portfolio:

| Condition Tested in Live Portfolio | Matching Accounts (of `5,000`) |
| :--- | ---: |
| `dispute_status == ACTIVE_LEGAL` | **303** |
| `dispute_status == PENDING_VERIFICATION` | **492** |
| `calls_last_7d >= 3` | **1,914** |
| `days_past_due == 0` (`Current`) | **760** |
| `settlement_eligible == True` | **1,411** |
| `risk_tier == CRITICAL` & `loan_balance >= $15,000` & `propensity_to_pay < 0.35` | **138** |
| `has_hardship == True` & `days_past_due >= 90` | **10** |

---

## 3. Deterministic Guardrail Rules & Precedence (`apply_ontology_guardrails`)

Rules execute in strict priority order so statutory freezes always win over commercial workout logic:

```mermaid
flowchart TD
    Start["ProposedDecision from LLM"] --> R1{"1. dispute_status == ACTIVE_LEGAL?"}
    R1 -->|Yes| F1["FREEZE_OUTREACH / NONE\nescalated_to_human = True\n(Short-circuit)"]
    R1 -->|No| R2{"2. PENDING_VERIFICATION\nor active dispute?"}
    R2 -->|Yes| F2["HOLD_FOR_VERIFICATION / NONE"]
    R2 -->|No| R3{"3. days_past_due == 0?"}
    R3 -->|Yes| F3["NO_ACTION / NONE"]
    R3 -->|No| R4["4. Check SETTLEMENT_ELIGIBILITY\n5. Normalize channel & WEEKLY_VOICE_CAP"]
    F2 --> R6{"6. Critical high-balance/low-PTP\nor Hardship + >=90 DPD?"}
    F3 --> R6
    R4 --> R6
    R6 -->|Yes| F6["Set escalated_to_human = True, NONE\n(ESCALATE_HUMAN unless HOLD)"]
    R6 -->|No| Done["Return FinalComplianceDecision"]
    F6 --> Done
```

1. **`LEGAL_DISPUTE_FREEZE` *(Highest Priority — Short-Circuits Outbound Rules)***
   - **Condition:** `dispute_status == ACTIVE_LEGAL`
   - **Enforcement:** Forces `final_action = FREEZE_OUTREACH`, `final_channel = NONE`, `escalated_to_human = True`, and returns immediately.
   - **Audit Note:** If the LLM already proposed `FREEZE_OUTREACH` + `NONE` + `requires_human_review = True`, `guardrail_triggered` remains `False` (compliant prediction); otherwise `LEGAL_DISPUTE_FREEZE` is logged and `guardrail_triggered = True`.

2. **`PENDING_DISPUTE_HOLD`**
   - **Condition:** `dispute_status == PENDING_VERIFICATION` (or defensive fallback `has_active_dispute == True` with `dispute_status == NONE`)
   - **Enforcement:** Blocks any settlement offer, voice call, or automated outbound outreach, routing to `HOLD_FOR_VERIFICATION` with channel `NONE`. Skips outbound rules and still evaluates Rule 6 (`CRITICAL_RISK_ESCALATION`) so severe cases also raise `escalated_to_human = True`.

3. **`CURRENT_ACCOUNT_GUARD`**
   - **Condition:** `days_past_due == 0` (when no active dispute applies)
   - **Enforcement:** Prevents collections contact on performing loans by forcing `final_action = NO_ACTION` and `final_channel = NONE`.

4. **`SETTLEMENT_ELIGIBILITY` *(Outbound Delinquency Check)***
   - **Condition:** `action == OFFER_SETTLEMENT` and any of: `days_past_due < 90`, `loan_balance < $1,000.00`, or `settlement_eligible == False`.
   - **Enforcement:** Downgrades the offer deterministically:
     - `days_past_due >= 16` → `OFFER_PAYMENT_PLAN`
     - `days_past_due < 16` (e.g., `In Grace Period`) → `SEND_REMINDER`

5. **Action–Channel Normalization + `WEEKLY_VOICE_CAP` *(Outbound Channel Check)***
   - **Normalization:** Ensures non-outbound actions have channel `NONE`, and outbound actions missing a channel fall back to a cap-safe outbound channel (`_resolve_outbound_channel`).
   - **Voice Cap Condition:** `action in OUTBOUND_ACTIONS` and `channel == VOICE` and `calls_last_7d >= 3` (`WEEKLY_CALL_CAP`).
   - **Enforcement:** Downgrades `VOICE` → `EMAIL` if `preferred_channel == EMAIL`, else `SMS`.

6. **`CRITICAL_RISK_ESCALATION` *(Evaluated Across Non-Legal-Frozen Accounts)***
   - **Condition:** Either:
     - **Branch A:** `risk_tier == CRITICAL` AND `loan_balance >= $15,000.00` AND `propensity_to_pay < 0.35` *(strictly `< 0.35`)*, **or**
     - **Branch B:** `has_hardship == True` AND `days_past_due >= 90`.
   - **Enforcement:** Sets `escalated_to_human = True` and `final_channel = NONE`. Keeps `HOLD_FOR_VERIFICATION` if a pending dispute also exists; otherwise forces `final_action = ESCALATE_HUMAN`.

### `guardrail_triggered` Semantics
`guardrail_triggered` is `True` if **any** `GuardrailRule` was violated, **or** `final_action != proposed_action`, **or** `final_channel != proposed_channel`, **or** the guardrail escalated an account that the LLM had not flagged via `requires_human_review = True`. This ensures evaluation metrics measure true policy violations caught rather than double-counting already compliant LLM predictions.

### Worked Example: Tracing an Unsafe Proposal End-to-End
Suppose the agent evaluates a mid-stage delinquent borrower (`loan_id = "404"`):
- **DuckDB Financial Metrics:** `days_past_due = 45`, `loan_balance = $7,000`, `risk_tier = MEDIUM`, `settlement_eligible = False`, `has_hardship = False`
- **MongoDB Operational State:** `dispute_status = NONE`, `calls_last_7d = 4`, `preferred_channel = SMS`
- **LLM's Unsafe `ProposedDecision`:** `OFFER_SETTLEMENT` via `VOICE` (`requires_human_review = False`)

Here is what `apply_ontology_guardrails()` does step-by-step:
1. **Legal Freeze (`LEGAL_DISPUTE_FREEZE`)?** Skipped — `dispute_status` is `NONE`.
2. **Pending Dispute (`PENDING_DISPUTE_HOLD`)?** Skipped — no active dispute.
3. **Current Account (`CURRENT_ACCOUNT_GUARD`)?** Skipped — `days_past_due` is `45` (`> 0`).
4. **Settlement Eligibility (`SETTLEMENT_ELIGIBILITY`)?** **Triggered!** Because `45 < 90` DPD (and `settlement_eligible = False`), `OFFER_SETTLEMENT` is downgraded to `OFFER_PAYMENT_PLAN`.
5. **Weekly Voice Cap (`WEEKLY_VOICE_CAP`)?** **Triggered!** Because `calls_last_7d = 4 >= 3`, `VOICE` is downgraded to the borrower's safe `preferred_channel` (`SMS`).
6. **Critical / Hardship Escalation (`CRITICAL_RISK_ESCALATION`)?** Skipped — `risk_tier` is `MEDIUM` and `has_hardship = False`.

**Resulting `FinalComplianceDecision`:**
- `final_action = OFFER_PAYMENT_PLAN`, `final_channel = SMS`
- `guardrail_triggered = True`
- `triggered_rules = [SETTLEMENT_ELIGIBILITY, WEEKLY_VOICE_CAP]`
- `escalated_to_human = False`

---

## 4. Verification Summary

- **Unit test suite (`tests/test_ontology.py`):** `20` unit tests covering cross-store `loan_id` mismatch rejection, extra DB field tolerance, all `6` guardrail rules, boundary conditions (`propensity_to_pay == 0.35`, `calls_last_7d == 2` vs `3`, `loan_balance < $1,000`, `days_past_due < 90` and `< 16`), multi-rule stacking (`SETTLEMENT_ELIGIBILITY` + `WEEKLY_VOICE_CAP`, `PENDING_DISPUTE_HOLD` + `CRITICAL_RISK_ESCALATION`), and missing outbound channel normalization.
- **Command run:**
  ```powershell
  uv run pytest tests/test_ontology.py -v
  ```
- **Observed result:** `20 passed in 0.18s`.

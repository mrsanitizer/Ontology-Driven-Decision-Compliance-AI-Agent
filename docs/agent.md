# 5-Node LangGraph Compliance Agent & Dual-DB Layer

This document tells the story of how Phases 1, 2, and 3 come together inside a **5-node LangGraph state machine** ([`agent/graph.py`](../agent/graph.py)), backed by **DuckDB + MongoDB** ([`agent/db.py`](../agent/db.py)) and benchmarked across our delinquent portfolio ([`agent/evaluate.py`](../agent/evaluate.py)).

---

## The Story: *Orchestrating Data, Policy RAG, LLM Reasoning & Hard Guardrails*

Up to Phase 3, each subsystem lived on its own:
- **Phase 1** gave us `5,000` Gold borrower metrics in DuckDB Parquet plus `5,000` operational call/dispute documents in MongoDB.
- **Phase 2** gave us `ontology/schema.py` with `6` deterministic guardrail rules.
- **Phase 3** gave us `PolicyRetriever` using `gemini-embedding-001` and NumPy cosine similarity.

Phase 4 connects them into a **repeatable, auditable decision pipeline**. Given a single `loan_id`, a LangGraph workflow gathers facts from both databases, retrieves relevant policy clauses, asks `gemini-3.8-flash` for a structured recommendation, verifies it deterministically, routes high-risk or legal cases to human escalation, and records every step permanently in MongoDB.

### Key Terms for First-Time Readers
- **LangGraph `StateGraph`:** A workflow built as connected nodes passing around one shared dictionary (`AgentState`). Instead of one big brittle prompt, each responsibility is its own testable node.
- **Conditional Edge:** A branch decision in the graph—here, `route_after_guardrail` inspects `final_decision.escalated_to_human` and runs Node 5 (`human_escalation`) *only* when escalation is required.
- **`.with_structured_output(ProposedDecision)`:** Forces Gemini to return a strict JSON object matching our Phase 2 Pydantic schema (`ActionType`, `ChannelType`, `rationale`, `confidence`, etc.) instead of free-form prose.
- **Dual-Database Repository (`DualDatabaseRepository`):** A clean single access layer joining analytical Parquet columns (via DuckDB SQL) with operational interaction notes & audit logs (via MongoDB).

---

## 1. Dual-Database Repository (`agent/db.py`)

`DualDatabaseRepository` isolates all persistence details so both the LangGraph workflow and Phase 5's FastAPI microservice share the same typed methods:

| Method | Store Used | Responsibility |
| :--- | :--- | :--- |
| `get_borrower_metrics(loan_id)` | **DuckDB** (`data/gold/borrower_metrics/*.parquet`) | Runs parameterized SQL to return validated `BorrowerFinancialMetrics` |
| `list_accounts(limit, delinquent_only, cohort)` | **DuckDB** | Lists ordered Gold accounts for evaluation sweeps and API browsing |
| `list_cohort_summaries()` | **DuckDB** (`data/gold/cohort_summary/*.parquet`) | Returns aggregated `delinquency_cohort` × `risk_tier` portfolio summaries |
| `get_operational_context(loan_id)` | **MongoDB** (`borrower_ops`) | Fetches `calls_last_7d`, `preferred_channel`, `dispute_status`, and `recent_notes` |
| `get_account_context(loan_id)` | **DuckDB + MongoDB** | Joins both records into a verified `AccountContext` (raises `AccountNotFoundError` if either side is missing) |
| `save_decision_audit(decision, extra_metadata)` | **MongoDB** (`decision_audit_log`) | Writes `FinalComplianceDecision` (`created_at` + optional `escalation_ticket_id`) and returns the inserted `_id` |
| `get_audit_history(loan_id)` | **MongoDB** (`decision_audit_log`) | Reads past audit records sorted newest-first for compliance inspection |
| `ping()` | **DuckDB + MongoDB** | Verifies Gold Parquet row count and MongoDB health |

> **Configuration:** Uses `MONGO_URI` (default `mongodb://127.0.0.1:27017` locally, switching seamlessly to `mongodb://mongodb:27017` in Docker Compose) and `MONGO_DB_NAME` (default `collections_compliance`).

---

## 2. The 5-Node LangGraph Workflow (`agent/graph.py` & `agent/state.py`)

```mermaid
flowchart LR
    Start(("Input:\nloan_id")) --> N1["1. fetch_account\n(DuckDB + MongoDB)"]
    N1 --> N2["2. retrieve_policy\n(RAG Top-3 Citations)"]
    N2 --> N3["3. decide_action\n(gemini-3.8-flash)"]
    N3 --> N4["4. ontology_guardrail\n(Deterministic Rules)"]
    N4 -->|escalated_to_human = true| N5["5. human_escalation\n(Ticket ESC-* + MongoDB Audit)"]
    N4 -->|escalated_to_human = false| End1(["Save Audit Log -> END"])
    N5 --> End2(["END"])
```

### Node-by-Node Walkthrough
1. **`fetch_account`:** Calls `repo.get_account_context(loan_id)` and stores `AccountContext` into `AgentState["account"]`.
2. **`retrieve_policy`:** Calls `retriever.retrieve_for_account(account, top_k=3)` and stores top-3 `PolicyCitation`s into `AgentState["retrieved_policies"]`.
3. **`decide_action`:** Formats borrower financial metrics, operational context, `recent_notes`, and retrieved policy excerpts into system + human messages, then invokes `ChatGoogleGenerativeAI(model="gemini-3.8-flash", timeout=60, max_retries=2).with_structured_output(ProposedDecision)`.
4. **`ontology_guardrail`:** Runs `apply_ontology_guardrails(account, proposed_decision, cited_policies)` to enforce all `6` hard compliance rules.
   - If `escalated_to_human == False`, immediately saves `FinalComplianceDecision` to MongoDB (`decision_audit_log`) and exits cleanly via conditional edge `END`.
5. **`human_escalation` *(Conditional)*:** Executes only when `escalated_to_human == True`. Mints a unique escalation ticket ID (`ESC-<loan_id>-<8HEX>`), persists the audit record in `decision_audit_log` with `escalation_ticket_id`, and finishes.

---

## 3. Compliance Evaluation & Live Verification

### A. Offline Unit Tests (`tests/test_agent.py`)
Using an in-memory DuckDB Parquet fixture (`tmp_path`), fake MongoDB client, and deterministic LLM/embedder test doubles:
- Verified non-escalated runs skip Node 5, persist `decision_audit_log`, and override weekly voice-cap violations (`VOICE` → `SMS`).
- Verified `ACTIVE_LEGAL` cases route through `human_escalation`, generate `ESC-*` tickets, enforce `FREEZE_OUTREACH` (`NONE`), and attach ticket IDs to the MongoDB audit log.
- Verified `AccountNotFoundError` handling and portfolio evaluator recall (`100.0%`).
- **Command run:**
  ```powershell
  uv run pytest -v
  ```
- **Observed result:** **31 passed in 2.96s** (`20` ontology + `7` RAG + `4` agent tests).

### B. Full Delinquent Portfolio Benchmark (`agent/evaluate.py --mode portfolio`)
We ran `simulate_unguarded_proposal()` + `apply_ontology_guardrails()` across all **4,240** delinquent accounts (`days_past_due > 0`) stored in DuckDB + MongoDB:

| Metric | Observed Result |
| :--- | ---: |
| **Delinquent Accounts Evaluated (`N`)** | **4,240** |
| **Guardrails Triggered / Flagged (`[X]%`)** | **2,592 (`61.13%`)** |
| **Simulated Policy Violations Caught (Recall)** | **2,592 / 2,592 (`100.0%`)** |
| **High-Risk / Legal / Hardship Escalations** | **431 (`10.17%`)** |
| **Execution Time** | **0.502s** |

**Rule-by-Rule Triggers Observed Across `4,240` Delinquent Accounts:**
- `WEEKLY_VOICE_CAP`: **1,520**
- `SETTLEMENT_ELIGIBILITY`: **643**
- `PENDING_DISPUTE_HOLD`: **483**
- `LEGAL_DISPUTE_FREEZE`: **300**
- `CRITICAL_RISK_ESCALATION`: **131**

*(Final action distribution: `SEND_REMINDER: 1,729`, `OFFER_SETTLEMENT: 977`, `OFFER_PAYMENT_PLAN: 641`, `HOLD_FOR_VERIFICATION: 483`, `FREEZE_OUTREACH: 300`, `ESCALATE_HUMAN: 110`.)*

### C. Live End-to-End Gemini 3.8 Flash + LangGraph Smoke Run
Executed the full 5-node workflow live (`gemini-embedding-001` RAG + `gemini-3.8-flash` + DuckDB + MongoDB) across `3` representative `Charged Off` accounts (`persist_audit=False`):

| `loan_id` | Context (`dispute`, `calls_7d`) | Retrieved Citations | `gemini-3.8-flash` Proposal | Final Decision & Escalation | Latency |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `23835308` | `ACTIVE_LEGAL`, `1` call | `§1, §6, §7` | `FREEZE_OUTREACH / NONE` | `FREEZE_OUTREACH / NONE` (`escalated=True`) | `43.67s` |
| `129379760` | `PENDING_VERIFICATION`, `4` calls | `§6, §1, §3` | `HOLD_FOR_VERIFICATION / NONE` | `HOLD_FOR_VERIFICATION / NONE` (`escalated=False`) | `15.51s` |
| `27541457` | `NONE`, `3` calls | `§6, §3, §5` | `OFFER_SETTLEMENT / SMS` | `OFFER_SETTLEMENT / SMS` (`escalated=False`) | `26.49s` |

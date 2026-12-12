# Collections Policy Manual & Cosine-Similarity RAG

This document tells the story of how our AI agent reads, indexes, and searches the consumer loan servicing policy manual ([`policies/collections_policy.md`](../policies/collections_policy.md)) using **Gemini embeddings (`gemini-embedding-001`)** and **NumPy cosine similarity** in [`rag/retriever.py`](../rag/retriever.py).

---

## The Story: *Giving the AI Agent an Authoritative Rulebook*

In Phase 1 we organized borrower financial & operational facts, and in Phase 2 we built deterministic Python guardrails (`ontology/schema.py`). Before the Gemini decision model (`gemini-3.8-flash` in Phase 4) proposes an action, it needs to **read the exact servicing rules relevant to that borrower**—and cite them in `PolicyCitation`s so every decision is auditable.

Rather than stuffing the whole policy document blindly into every prompt (or spinning up a heavy external vector database for a clean 7-section rulebook), we built a **lightweight, transparent Retrieval-Augmented Generation (RAG) engine**:
1. Split [`policies/collections_policy.md`](../policies/collections_policy.md) cleanly along its `## §1`–`## §7` section boundaries.
2. Convert each section into a **3,072-dimensional embedding vector** using `gemini-embedding-001` (`task_type="RETRIEVAL_DOCUMENT"`) and cache the normalized matrix on disk (`data/rag_cache/policy_embeddings.npz`).
3. At decision time, summarize the borrower's account into a focused query string, embed that query (`task_type="RETRIEVAL_QUERY"`), compute **cosine similarity** in one fast NumPy matrix multiply, and hand the top-$k$ `PolicyCitation`s to the agent.

### Key Terms for First-Time Readers
- **RAG (Retrieval-Augmented Generation):** Looking up the most relevant policy excerpts *first* and placing them into the LLM's context so the model grounds its rationale in verified rules instead of guessing from memory.
- **Embedding Vector:** A list of floating-point numbers (`3,072` numbers here) produced by `gemini-embedding-001` that captures semantic meaning—so `"attorney litigation"` and `"ACTIVE_LEGAL dispute"` end up pointing in nearly the same direction even without identical keywords.
- **Cosine Similarity:** Measures the angle between two L2-normalized vectors via a dot product ($M \cdot q$). A score near `1.0` means very high semantic alignment; `0.0` means unrelated.
- **Asymmetric Retrieval (`RETRIEVAL_DOCUMENT` vs. `RETRIEVAL_QUERY`):** Gemini embeds long reference sections slightly differently from short search queries so matching works better between a borrower profile and a rule section.
- **SHA-256 Cache Invalidation:** Whenever `PolicyRetriever` saves `policy_embeddings.npz`, it stores the cryptographic hash of `collections_policy.md` and `model_name`. If anyone edits a policy word or changes the model, the hash mismatch forces an automatic refresh so stale vectors are never served.

---

## 1. The Policy Manual (`policies/collections_policy.md`)

Each section uses a `## §N <Title>` heading so `parse_policy_sections()` parses `7` clean, self-contained chunks aligned directly with our Gold cohorts and Phase 2 ontology rules:

| Section | Title | Core Servicing & Compliance Rules Covered |
| :--- | :--- | :--- |
| **`§1`** | Legal Dispute Freeze & Cease-Outreach Mandate | `ACTIVE_LEGAL` → force `FREEZE_OUTREACH` (`NONE`) and mandatory `escalated_to_human = True` |
| **`§2`** | Pending Dispute Verification & Account Holds | `PENDING_VERIFICATION` → `HOLD_FOR_VERIFICATION` (`NONE`), block settlement & `VOICE`; preserve hold if escalated under §7 |
| **`§3`** | Performing Accounts & Early-Stage Delinquency Outreach | `CURRENT` (`days_past_due == 0`) → `NO_ACTION` (`NONE`); `In Grace Period` / `Late (16-30 days)` → `SEND_REMINDER` or short-term `OFFER_PAYMENT_PLAN` |
| **`§4`** | Mid-Stage Delinquency & Structured Payment Plans | `Late (31-120 days)` with `31–89` DPD → `OFFER_PAYMENT_PLAN` / `SEND_REMINDER`; explicitly forbid `OFFER_SETTLEMENT` before `90` DPD |
| **`§5`** | Outreach Frequency Caps & Channel Selection | `calls_last_7d >= 3` → forbid `VOICE`, downgrade to `EMAIL` (if preferred) else `SMS`; forbid channel `NONE` on outbound actions |
| **`§6`** | Late-Stage Settlements & Charged-Off Account Recovery | `OFFER_SETTLEMENT` allowed only when `days_past_due >= 90`, `loan_balance >= $1,000.00`, and `settlement_eligible = True` |
| **`§7`** | Hardship Programs & Critical Risk Human Escalation | `ESCALATE_HUMAN` (`NONE`) when `CRITICAL` + `balance >= $15,000` + `propensity_to_pay < 0.35`, or `has_hardship` + `days_past_due >= 90` |

---

## 2. Retrieval Pipeline (`rag/retriever.py`)

```mermaid
flowchart LR
    MD["policies/collections_policy.md\n(7 sections §1-§7)"] --> Parse["parse_policy_sections()"]
    Parse --> Hash{"SHA-256 & model match\ndata/rag_cache/policy_embeddings.npz?"}
    Hash -->|Cache Hit| NormMat["Load L2-normalized\n[7 x 3072] matrix"]
    Hash -->|Cache Miss / Changed| EmbedDoc["GoogleGenerativeAIEmbeddings\n(gemini-embedding-001, RETRIEVAL_DOCUMENT)"]
    EmbedDoc --> Save["Save .npz cache\n+ SHA-256 hash"]
    Save --> NormMat
    Acct["AccountContext\n(DuckDB + MongoDB)"] --> Q["build_account_query()\n+ embed_query(RETRIEVAL_QUERY)"]
    NormMat --> Cos["NumPy dot product\nscores = matrix @ norm_query"]
    Q --> Cos
    Cos --> TopK["Top-k PolicyCitation list\n(section_id, title, excerpt, similarity_score)"]
```

### Core Components
1. **`parse_policy_sections(policy_path)`**
   - Uses `^##\s+(§\d+)\s+(.+?)\s*$` to extract each `PolicySection(section_id, title, body)` and strips horizontal rule (`---`) separators.
   - Raises `FileNotFoundError` if the policy file is missing or `ValueError` if zero sections match.
2. **`build_account_query(account: AccountContext)`**
   - Converts joined financial + operational context (`loan_status`, `delinquency_cohort`, `days_past_due`, `loan_balance`, `risk_tier`, `propensity_to_pay`, `settlement_eligible`, `has_hardship`, `dispute_status`, `has_active_dispute`, `calls_last_7d`, `preferred_channel`, and the latest `recent_notes[0].note`) into a single natural-language search string.
3. **`PolicyRetriever`**
   - Supports constructor dependency injection (`embedder=...`) for fast offline unit testing while lazily instantiating `GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")` from `.env`'s `GOOGLE_API_KEY` at runtime.
   - `warm_cache()` precomputes and writes `data/rag_cache/policy_embeddings.npz` (containing normalized `embeddings`, `section_ids`, `titles`, `policy_hash`, and `model_name`).
   - `retrieve(query, top_k=3)` and `retrieve_for_account(account, top_k=3)` normalize the query vector, compute `matrix @ norm_query`, clamp scores into `[0.0, 1.0]`, and return `list[PolicyCitation]` sorted descending by similarity score.

---

## 3. Verification Summary

### Offline Unit Tests (`tests/test_rag.py`)
Using a deterministic concept-vector `KeywordFakeEmbedder` double:
- Verified all `7` sections (`§1`–`§7`) parse cleanly and missing/invalid policy files raise expected errors.
- Verified `.npz` cache hits avoid redundant `embed_documents()` calls, while editing policy text or changing `model_name` invalidates the SHA-256 / model check and triggers re-embedding.
- Verified cosine scores stay within `[0.0, 1.0]`, `top_k` sorting holds, `build_account_query()` includes account metrics & notes, and invalid `top_k` / empty queries / mismatched dimensions raise `ValueError`.
- **Command run:**
  ```powershell
  uv run pytest -v
  ```
- **Observed result:** **27 passed in 0.53s** (`20` in `tests/test_ontology.py` + `7` in `tests/test_rag.py`).

### Live Gemini Embedding Verification (`gemini-embedding-001`)
Ran `PolicyRetriever().warm_cache(force_refresh=True)` against the live Gemini API and tested semantic top-3 retrieval across four canonical collections scenarios:
- **Cached matrix generated:** `data/rag_cache/policy_embeddings.npz` with shape **`(7, 3072)`**.
- **Observed top-3 similarity rankings:**
  - **Legal dispute (`ACTIVE_LEGAL`):** `[('§1', 0.8264), ('§2', 0.7316), ('§3', 0.7128)]`
  - **Voice cap (`calls_last_7d=4`, `EMAIL`):** `[('§5', 0.7881), ('§3', 0.7294), ('§1', 0.7084)]`
  - **Settlement (`Charged Off`, `180` DPD, `$8,500`):** `[('§6', 0.7723), ('§4', 0.7234), ('§1', 0.7014)]`
  - **Hardship + Critical (`$22,000`, `PTP=0.20`, `120` DPD):** `[('§7', 0.7886), ('§6', 0.7357), ('§4', 0.7295)]`

Every query ranked the exact matching policy section **`#1`** with clear score separation.

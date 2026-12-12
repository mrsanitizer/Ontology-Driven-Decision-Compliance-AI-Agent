# Ontology-Driven Decision & Compliance AI Agent

A containerized FinTech consumer loan servicing & collections decision microservice. It transforms raw LendingClub credit records through a **PySpark Medallion Lakehouse (`Bronze → Silver → Gold`)**, combines **DuckDB SQL** financial analytics with **MongoDB** interaction histories and **Gemini cosine-similarity RAG**, and bounds **LangGraph + Gemini `3.8-flash`** recommendations behind **deterministic Pydantic domain ontology guardrails**—exposed via async **FastAPI** and **Docker Compose**.

---

## Architecture Overview

```mermaid
flowchart LR
    Raw["LendingClub CSV.gz\n(2.26M rows -> 5,000 sample)"] --> ETL["PySpark Medallion ETL\nBronze -> Silver -> Gold"]
    ETL --> Duck["DuckDB SQL\n(data/gold/*.parquet)"]
    ETL --> MongoOps["MongoDB\n(borrower_ops)"]
    Policy["Collections Policy Manual\n(policies/collections_policy.md)"] --> RAG["Gemini Embeddings RAG\n(gemini-embedding-001 + NumPy)"]
    Duck --> G1["1. fetch_account"]
    MongoOps --> G1
    G1 --> G2["2. retrieve_policy"]
    RAG --> G2
    G2 --> G3["3. decide_action\n(gemini-3.8-flash)"]
    G3 --> G4["4. ontology_guardrail\n(6 Pydantic Rules)"]
    G4 -->|escalated_to_human = true| G5["5. human_escalation\n(Ticket + MongoDB Audit)"]
    G4 -->|escalated_to_human = false| Audit["MongoDB\n(decision_audit_log)"]
    G5 --> Audit
    API["Async FastAPI Service\nPOST /decide-action (:8000)"] <--> G1
```

---

## Implemented Modules & Highlights

1. **Medallion Data Lakehouse (`etl/`):**
   - [`etl/bronze.py`](etl/bronze.py): Deterministic stratified `5,000`-account sample from `accepted_2007_to_2018Q4.csv.gz` (`2,260,701` rows, `151` → `53` source + `2` lineage columns).
   - [`etl/silver.py`](etl/silver.py): Deduplicated, ANSI-safe Parquet (`data/silver/loans_clean`) resolving LendingClub float-integer formatting and `Charged Off` `out_prncp = 0` principal balances.
   - [`etl/gold.py`](etl/gold.py): Computes `days_past_due`, `delinquency_cohort`, `propensity_to_pay`, `risk_tier`, and `settlement_eligible` in Parquet (`data/gold/`) for **DuckDB**, plus seeds `5,000` semi-structured operational documents (`borrower_ops`) and `decision_audit_log` indexes in **MongoDB (`mongo:8.0`)**.
2. **Domain Ontology & Deterministic Compliance Guardrails (`ontology/`):**
   - [`ontology/schema.py`](ontology/schema.py): Closed `Enum` vocabularies (`ActionType`, `ChannelType`, `DisputeStatus`, `DelinquencyCohort`, `RiskTier`, `GuardrailRule`), strict cross-store Pydantic contracts (`AccountContext`), and `apply_ontology_guardrails()` enforcing `LEGAL_DISPUTE_FREEZE`, `PENDING_DISPUTE_HOLD`, `CURRENT_ACCOUNT_GUARD`, `SETTLEMENT_ELIGIBILITY`, `WEEKLY_VOICE_CAP`, and `CRITICAL_RISK_ESCALATION`.
   - **Benchmark across `4,240` delinquent accounts:** Flags **`61.13%`** (`2,592 / 4,240`) of simulated unguarded violations with **`100.0%`** violation catch recall and routes **`431`** (`10.17%`) high-risk/legal/hardship accounts to human escalation.
3. **Collections Policy Manual & RAG (`policies/`, `rag/`):**
   - [`policies/collections_policy.md`](policies/collections_policy.md) & [`rag/retriever.py`](rag/retriever.py): Structured `§1`–`§7` policy sections indexed via `GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")`, cached on disk (`data/rag_cache/policy_embeddings.npz`) with SHA-256 invalidation, and ranked via NumPy cosine similarity.
4. **Dual-DB & 5-Node LangGraph Agent (`agent/`):**
   - [`agent/db.py`](agent/db.py), [`agent/state.py`](agent/state.py), [`agent/graph.py`](agent/graph.py), [`agent/evaluate.py`](agent/evaluate.py): Joins DuckDB + MongoDB in `fetch_account`, retrieves top-3 RAG citations, runs `gemini-3.8-flash` with `.with_structured_output(ProposedDecision)`, applies deterministic ontology overrides, conditionally executes `human_escalation` (`ESC-*` tickets), and logs every audit trail to MongoDB.
5. **Async FastAPI Microservice & Docker Stack (`api/`, `Dockerfile`, `docker-compose.yml`):**
   - [`api/main.py`](api/main.py): Exposes `GET /health`, `POST /decide-action`, `GET /accounts/{loan_id}`, `GET /audit/{loan_id}`, and `GET /cohorts`.
   - [`Dockerfile`](Dockerfile) & [`docker-compose.yml`](docker-compose.yml): Runs `compliance-mongodb` (`:27017`) and slim `compliance-agent-api` (`:8000`) with health checks and read-only Gold Parquet mounting.

---

## Prerequisites

- **Python 3.13** managed via [`uv`](https://docs.astral.sh/uv/)
- **Docker Desktop** (for MongoDB `8.0` and containerized FastAPI)
- **Java 17 (Eclipse Temurin JDK 17)** with `JAVA_HOME` configured *(only needed if re-running the one-time PySpark ETL in `etl/`)*
- **Google Gemini API key:** Set `GOOGLE_API_KEY=...` in `.env`

---

## Quick Start

### 1. Local Setup & One-Time ETL
```powershell
# Install Python dependencies (including dev tools pytest & httpx)
uv sync

# Start MongoDB first if running ETL from scratch
docker compose up -d --wait mongodb

# Download accepted_2007_to_2018Q4.csv.gz into data/ and run Medallion ETL
uv run python -m etl.bronze
uv run python -m etl.silver
uv run python -m etl.gold
```

### 2. Run the Full Containerized Microservice (`api` + `mongodb`)
```powershell
docker compose up --build -d --wait
docker compose ps
```
Open interactive Swagger docs at `http://127.0.0.1:8000/docs`, or invoke the decision endpoint directly:
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/decide-action" `
  -ContentType "application/json" -Body '{"loan_id": "23835308"}'
```

### 3. Run Tests & Portfolio Evaluation Locally
```powershell
# Run all unit & integration tests (35 tests across ontology, RAG, agent, and FastAPI)
uv run pytest -v

# Benchmark deterministic guardrails across all 4,240 delinquent accounts
uv run python -m agent.evaluate --mode portfolio

# Optional: run a live Gemini 3.8 Flash sample end-to-end
uv run python -m agent.evaluate --mode live --per-cohort 1
```

---

## Documentation

- [Medallion Architecture & Data Dictionary](docs/medallion.md) — Bronze, Silver, and Gold PySpark rules, column selections, null imputation, formulas, and MongoDB seeding.
- [Domain Ontology & Deterministic Guardrails](docs/ontology.md) — Closed vocabularies, Pydantic data contracts, 6 compliance rules, precedence diagram, and worked walkthrough.
- [Collections Policy Manual & Cosine RAG](docs/rag.md) — Policy structure (`§1`–`§7`), Gemini embeddings, `.npz` SHA-256 caching, and similarity scoring.
- [5-Node LangGraph Agent & Evaluation](docs/agent.md) — Dual-DB repository, LangGraph `StateGraph` design, 4,240-account evaluation metrics, and live `gemini-3.8-flash` runs.
- [Async FastAPI & Docker Packaging](docs/api_docker.md) — Container design, REST endpoints, Compose orchestration, and live Docker verification.

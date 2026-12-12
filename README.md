# Ontology-Driven Decision & Compliance AI Agent

A local, containerized AI decision microservice for consumer loan servicing and collections. The system transforms LendingClub credit records through a PySpark Medallion pipeline (`Bronze → Silver → Gold`), pairs DuckDB SQL analytics over Gold Parquet with MongoDB operational interaction histories, and bounds Gemini-powered LangGraph decision-making with deterministic Pydantic compliance guardrails.

---

## Architecture Overview

1. **Medallion Data Lakehouse (`etl/`):**
   - **Bronze (`etl/bronze.py`):** Stratified, deterministic `5,000`-account sample from `accepted_2007_to_2018Q4.csv.gz` (`2,260,701` rows).
   - **Silver (`etl/silver.py`):** Deduplicated, ANSI-safe type-cast, null-imputed Parquet (`data/silver/loans_clean`) with recoverable `loan_balance` derivation.
   - **Gold (`etl/gold.py`):** Delinquency cohorts, `days_past_due`, `propensity_to_pay` scores, and `risk_tier` stored in Parquet (`data/gold/`) for DuckDB SQL, plus deterministic operational telemetry (`borrower_ops`) and `decision_audit_log` indexes in MongoDB.
2. **Dual Storage Layer:**
   - **DuckDB:** Direct SQL queries over `data/gold/borrower_metrics` and `data/gold/cohort_summary` Parquet files.
   - **MongoDB (`mongo:8.0` via Docker Compose):** Semi-structured servicing/dispute logs and decision audit trail.
3. **Upcoming Phases:**
   - **Domain Ontology & Guardrails (`ontology/`):** Typed Pydantic models and deterministic compliance overrides.
   - **Policy RAG & LangGraph Agent (`policies/`, `rag/`, `agent/`):** `gemini-embedding-001` cosine retrieval + 5-node `StateGraph` with `gemini-3.8-flash`.
   - **API & Container Packaging (`api/`, `Dockerfile`):** Asynchronous FastAPI (`POST /decide-action`) + Docker Compose stack.

---

## Local Prerequisites

- **Python 3.13** managed via [`uv`](https://docs.astral.sh/uv/)
- **Java 17 (Eclipse Temurin JDK 17)** with `JAVA_HOME` configured (required by PySpark 4.3)
- **Docker Desktop** (for local MongoDB `8.0`)

---

## Quick Start (Current Milestone: Medallion ETL & Dual Storage)

1. **Install Python dependencies:**
   ```powershell
   uv sync
   ```
2. **Start local MongoDB (`mongo:8.0` on `127.0.0.1:27017`):**
   ```powershell
   docker compose up -d --wait
   ```
3. **Place the LendingClub dataset:**
   Download `accepted_2007_to_2018Q4.csv.gz` to `data/accepted_2007_to_2018Q4.csv.gz`.
4. **Run the Medallion ETL stages in order:**
   ```powershell
   uv run python -m etl.bronze
   uv run python -m etl.silver
   uv run python -m etl.gold
   ```
   *(Pass `--keep-ui` to any stage to keep the Spark Web UI open at `http://localhost:4040` after completion.)*

---

## Documentation

- [Medallion Architecture & Data Dictionary](docs/medallion.md) — Detailed Bronze, Silver, and Gold rules, column selections, null imputation, formulas, and cohort outputs.

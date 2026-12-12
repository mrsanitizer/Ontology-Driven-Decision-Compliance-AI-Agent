# Async FastAPI Microservice & Docker Packaging

This document tells the story of how we exposed the 5-node LangGraph compliance agent through an asynchronous **FastAPI** service ([`api/main.py`](../api/main.py)) and packaged the multi-service environment with **Docker** and **Docker Compose** ([`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml)).

---

## The Story: *Separating Heavy ETL Build Time from Slim Microservice Runtime*

In Phase 1, our Medallion ETL needed **PySpark 4.3 + Java 17** to transform `2.26M` LendingClub rows into clean Gold Parquet tables. Once those Gold Parquet files and `policy_embeddings.npz` exist on disk, **neither PySpark nor Java is needed to serve live decisions**:
- `DuckDB` reads Gold Parquet directly in pure native C++ bindings.
- `PolicyRetriever` computes NumPy cosine similarity against `data/rag_cache/policy_embeddings.npz`.
- `LangGraph` + `ChatGoogleGenerativeAI` call Gemini (`gemini-3.8-flash` & `gemini-embedding-001`) and store audit records in `MongoDB`.

So in Phase 5 we built a **two-container architecture**:
1. **`compliance-mongodb` (`mongo:8.0`):** Holds `borrower_ops` (`5,000` operational docs) and `decision_audit_log`.
2. **`compliance-agent-api` (`python:3.13-slim` + Uvicorn/FastAPI):** Skips installing `pyspark` & `py4j` (`uv sync --no-install-package pyspark --no-install-package py4j`, cutting container dependency build time from `154.2s` to `36.1s`), mounts `./data/gold` (`:ro`) and `./data/rag_cache`, connects to MongoDB over Docker DNS (`mongodb://mongodb:27017`), and exposes REST endpoints on `127.0.0.1:8000`.

### Key Terms for First-Time Readers
- **FastAPI:** A modern Python web framework that uses Pydantic types to validate JSON requests, generate interactive Swagger docs (`/docs`), and serialize responses automatically.
- **Uvicorn & `asyncio.to_thread`:** Uvicorn runs the async HTTP event loop. Because DuckDB queries, NumPy math, and PyMongo calls are synchronous, endpoints offload work via `await asyncio.to_thread(...)` so the server stays responsive under concurrent requests.
- **Docker Healthcheck (`depends_on: condition: service_healthy`):** Docker Compose waits until `compliance-mongodb` answers `mongosh db.adminCommand('ping')` before booting `compliance-agent-api`, and waits until `GET /health` returns HTTP `200` before reporting the stack ready.
- **`.dockerignore`:** Keeps huge or local-only files (`data/`, `.venv/`, `.git/`, `tests/`, `.env`) out of the image build context (keeping build context at just **`1.64 kB`**). Runtime secrets (`GOOGLE_API_KEY`) and Gold data are injected cleanly via `env_file` and bind mounts instead of baking them into image layers.

---

## 1. Multi-Container Architecture (`docker-compose.yml` & `Dockerfile`)

```mermaid
flowchart LR
    Client["Client / Swagger UI\nhttp://127.0.0.1:8000"] --> API["compliance-agent-api\nFastAPI + Uvicorn (:8000)"]
    HostGold["Host Bind Mount\n./data/gold (:ro)"] --> API
    HostCache["Host Bind Mount\n./data/rag_cache"] --> API
    Env[".env (GOOGLE_API_KEY)"] -. env_file .-> API
    API -->|MONGO_URI=mongodb://mongodb:27017| Mongo["compliance-mongodb\nmongo:8.0 (:27017)"]
    Vol["Docker Volume\nmongodb_data:/data/db"] <--> Mongo
```

### Design Highlights
- **Slim Runtime Image (`Dockerfile`):** Installs `uv` inside `python:3.13-slim`, runs `uv sync --frozen --no-dev --no-editable --no-install-package pyspark --no-install-package py4j` (`67` packages installed in `36.1s`), copies runtime modules (`ontology/`, `policies/`, `rag/`, `agent/`, `api/`), and configures a native Python `urllib.request` `HEALTHCHECK`.
- **Registry Compatibility:** Avoids pulling from `ghcr.io` by installing `uv` via `pip install --no-cache-dir uv` inside `python:3.13-slim`, ensuring builds succeed behind TLS-inspecting proxies where `ghcr.io` may fail certificate verification.
- **Clean Lifespan Wiring (`api/main.py`):** `create_app(repo=..., retriever=..., llm=...)` constructs shared repository, retriever, and compiled LangGraph instances once cleanly (and supports dependency injection for isolated tests).

---

## 2. REST API Endpoints (`api/main.py`)

Interactive OpenAPI documentation is served automatically at **`http://127.0.0.1:8000/docs`**.

| Method & Path | Purpose | Status Codes & Behavior |
| :--- | :--- | :--- |
| **`GET /health`** | Readiness probe verifying DuckDB Gold Parquet & MongoDB connectivity | `200 OK` (`duckdb_gold_accounts`, `mongodb_borrower_ops`, `mongodb_audit_logs`) or `503` if storage is unreachable |
| **`POST /decide-action`** | Runs the 5-node LangGraph workflow for `{"loan_id": "..."}` and persists the audit decision | `200 OK` (`decision`, `audit_log_id`, `escalation_ticket_id`, `account_summary`), `404` if missing, `422` if blank, `503` if API key missing |
| **`GET /accounts/{loan_id}`** | Returns the joined DuckDB financial metrics + MongoDB operational context (`AccountContext`) | `200 OK` or `404` if missing from either store |
| **`GET /audit/{loan_id}`** | Lists persisted compliance decision audit history newest-first (`?limit=20`, `1..100`) | `200 OK` (`loan_id`, `count`, `audit_logs`) |
| **`GET /cohorts`** | Returns aggregated Gold delinquency cohort × risk tier metrics from DuckDB | `200 OK` (`count`, `cohorts`) |

### Example Request (`POST /decide-action`)
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/decide-action" `
  -ContentType "application/json" -Body '{"loan_id": "23835308"}'
```

> **Windows Proxy Note:** If your shell sets `HTTP_PROXY` / `HTTPS_PROXY`, use `httpx.Client(trust_env=False)` or `curl --noproxy 127.0.0.1 ...` when calling `127.0.0.1:8000` so localhost traffic isn't sent to an external proxy.

---

## 3. Running & Stopping the Stack

```powershell
# Start both MongoDB and FastAPI (build image + wait until healthy)
docker compose up --build -d --wait

# Inspect running status & ports
docker compose ps

# Follow API logs
docker compose logs -f api

# Stop containers (preserves mongodb_data volume)
docker compose down
```

---

## 4. Verification Summary

### A. Automated API & Full Project Unit Suite (`tests/test_api.py` + All Suites)
- **Command run:**
  ```powershell
  uv run pytest -v
  ```
- **Observed result:** **35 passed in 6.94s** (`20` ontology + `7` RAG + `4` agent + `4` FastAPI tests covering `/health`, `/cohorts`, `/accounts/{loan_id}`, `/decide-action`, `/audit/{loan_id}`, `404`, and `422`).

### B. Live Multi-Container Docker Compose End-to-End Check
Started `compliance-mongodb` (`mongo:8.0`) + `compliance-agent-api` (`uvicorn api.main:app`) via `docker compose up --build -d --wait` and queried all live HTTP endpoints on `http://127.0.0.1:8000`:
- **`GET /health`** → `200 OK` (`{"status": "ok", "duckdb_gold_accounts": 5000, "mongodb_borrower_ops": 5000, "mongodb_audit_logs": 0}`)
- **`GET /cohorts`** → `200 OK` (`count = 8`)
- **`GET /accounts/23835308`** → `200 OK` (`Charged Off`, `ACTIVE_LEGAL`)
- **`POST /decide-action` (`{"loan_id": "23835308"}`)** → `200 OK`:
  - Ran live 5-node LangGraph workflow inside Docker (`gemini-embedding-001` RAG `§1, §6, §7` + `gemini-3.8-flash` + Pydantic guardrails)
  - Returned `final_action: "FREEZE_OUTREACH"`, `final_channel: "NONE"`, `escalated_to_human: true`, `confidence: 0.99`
  - Generated & persisted `escalation_ticket_id: "ESC-23835308-FDE513EF"` and `audit_log_id: "6b1d47735e2fad82bc26e70f"` in `compliance-mongodb`
- **`GET /audit/23835308`** → `200 OK` (`count = 1`, `ticket = "ESC-23835308-FDE513EF"`).

"""FastAPI REST service exposing the 5-node compliance decision workflow."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field

from agent.db import AccountNotFoundError, DualDatabaseRepository
from agent.graph import build_compliance_graph
from ontology.schema import AccountContext, FinalComplianceDecision
from rag.retriever import PolicyRetriever


class DecideActionRequest(BaseModel):
    """Input payload for POST /decide-action."""

    loan_id: str = Field(
        min_length=1,
        description="Unique LendingClub loan_id present in Gold Parquet and MongoDB.",
        examples=["23835308"],
    )


class AccountDecisionSummary(BaseModel):
    """Key borrower metrics surfaced alongside the compliance decision."""

    loan_status: str
    delinquency_cohort: str
    risk_tier: str
    days_past_due: int
    loan_balance: float
    propensity_to_pay: float
    dispute_status: str
    calls_last_7d: int
    preferred_channel: str


class DecideActionResponse(BaseModel):
    """Auditable response returned by POST /decide-action."""

    decision: FinalComplianceDecision
    audit_log_id: str | None = None
    escalation_ticket_id: str | None = None
    account_summary: AccountDecisionSummary


class AuditHistoryResponse(BaseModel):
    """Response returned by GET /audit/{loan_id}."""

    loan_id: str
    count: int
    audit_logs: list[dict[str, Any]]


class CohortsResponse(BaseModel):
    """Response returned by GET /cohorts."""

    count: int
    cohorts: list[dict[str, Any]]


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: str
    duckdb_gold_accounts: int
    mongodb_borrower_ops: int
    mongodb_audit_logs: int


def create_app(
    *,
    repo: DualDatabaseRepository | None = None,
    retriever: PolicyRetriever | None = None,
    llm: Any | None = None,
) -> FastAPI:
    """Create the FastAPI application with optional dependency overrides for testing."""
    shared_repo = repo or DualDatabaseRepository()
    shared_retriever = retriever or PolicyRetriever()
    compiled_graph = build_compliance_graph(
        repo=shared_repo,
        retriever=shared_retriever,
        llm=llm,
        persist_audit=True,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.repo = shared_repo
        application.state.graph = compiled_graph
        yield
        if repo is None:
            shared_repo.close()

    application = FastAPI(
        title="Ontology-Driven Decision & Compliance AI Agent",
        version="0.1.0",
        description=(
            "FinTech consumer loan servicing decision microservice powered by "
            "DuckDB (Gold Parquet), MongoDB, Gemini Policy RAG, LangGraph, and "
            "deterministic Pydantic compliance guardrails."
        ),
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        try:
            metrics = await asyncio.to_thread(shared_repo.ping)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Storage health check failed: {exc}",
            ) from exc
        return HealthResponse(status="ok", **metrics)

    @application.post(
        "/decide-action",
        response_model=DecideActionResponse,
        tags=["decisions"],
    )
    async def decide_action(payload: DecideActionRequest) -> DecideActionResponse:
        clean_id = payload.loan_id.strip()
        if not clean_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="loan_id must not be blank.",
            )

        try:
            state = await asyncio.to_thread(
                compiled_graph.invoke,
                {"loan_id": clean_id},
            )
        except AccountNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except EnvironmentError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Decision pipeline failed for loan '{clean_id}': {exc}",
            ) from exc

        account: AccountContext = state["account"]
        decision: FinalComplianceDecision = state["final_decision"]
        fin = account.financial
        op = account.operational

        return DecideActionResponse(
            decision=decision,
            audit_log_id=state.get("audit_log_id"),
            escalation_ticket_id=state.get("escalation_ticket_id"),
            account_summary=AccountDecisionSummary(
                loan_status=fin.loan_status,
                delinquency_cohort=fin.delinquency_cohort.value,
                risk_tier=fin.risk_tier.value,
                days_past_due=fin.days_past_due,
                loan_balance=fin.loan_balance,
                propensity_to_pay=fin.propensity_to_pay,
                dispute_status=op.dispute_status.value,
                calls_last_7d=op.calls_last_7d,
                preferred_channel=op.preferred_channel.value,
            ),
        )

    @application.get(
        "/accounts/{loan_id}",
        response_model=AccountContext,
        tags=["accounts"],
    )
    async def get_account(loan_id: str) -> AccountContext:
        try:
            return await asyncio.to_thread(shared_repo.get_account_context, loan_id.strip())
        except AccountNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    @application.get(
        "/audit/{loan_id}",
        response_model=AuditHistoryResponse,
        tags=["audit"],
    )
    async def get_audit_history(
        loan_id: str,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> AuditHistoryResponse:
        clean_id = loan_id.strip()
        records = await asyncio.to_thread(
            shared_repo.get_audit_history, clean_id, limit=limit
        )
        return AuditHistoryResponse(
            loan_id=clean_id,
            count=len(records),
            audit_logs=records,
        )

    @application.get(
        "/cohorts",
        response_model=CohortsResponse,
        tags=["analytics"],
    )
    async def get_cohorts() -> CohortsResponse:
        cohorts = await asyncio.to_thread(shared_repo.list_cohort_summaries)
        return CohortsResponse(count=len(cohorts), cohorts=cohorts)

    return application


app = create_app()

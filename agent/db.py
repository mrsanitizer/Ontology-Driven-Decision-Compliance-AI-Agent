"""Dual-database repository combining DuckDB (Gold Parquet) and MongoDB."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import duckdb
from pymongo import ASCENDING, DESCENDING, MongoClient

from ontology.schema import (
    AccountContext,
    BorrowerFinancialMetrics,
    BorrowerOperationalContext,
    FinalComplianceDecision,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BORROWER_METRICS_PATH = (
    PROJECT_ROOT / "data" / "gold" / "borrower_metrics" / "*.parquet"
)
DEFAULT_COHORT_SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "gold" / "cohort_summary" / "*.parquet"
)
DEFAULT_MONGO_DB_NAME = "collections_compliance"


class AccountNotFoundError(KeyError):
    """Raised when a loan_id is missing from DuckDB Gold Parquet or MongoDB."""


def _resolve_mongo_uri(mongo_uri: str | None = None) -> str:
    return mongo_uri or os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017")


def _resolve_mongo_db_name(db_name: str | None = None) -> str:
    return db_name or os.getenv("MONGO_DB_NAME", DEFAULT_MONGO_DB_NAME)


def _parquet_glob(path: Path | str) -> str:
    """Return a POSIX-style Parquet path/glob safe for DuckDB read_parquet()."""
    resolved = Path(path)
    if resolved.is_dir():
        return (resolved / "*.parquet").as_posix()
    return resolved.as_posix()


class DualDatabaseRepository:
    """Thread-safe access layer over DuckDB Gold Parquet and MongoDB collections."""

    def __init__(
        self,
        borrower_metrics_path: Path | str = DEFAULT_BORROWER_METRICS_PATH,
        cohort_summary_path: Path | str = DEFAULT_COHORT_SUMMARY_PATH,
        mongo_uri: str | None = None,
        mongo_db_name: str | None = None,
        mongo_client: Any | None = None,
    ) -> None:
        self.borrower_metrics_glob = _parquet_glob(borrower_metrics_path)
        self.cohort_summary_glob = _parquet_glob(cohort_summary_path)
        self.mongo_uri = _resolve_mongo_uri(mongo_uri)
        self.mongo_db_name = _resolve_mongo_db_name(mongo_db_name)
        self._client = mongo_client

    def _get_mongo_client(self) -> Any:
        if self._client is None:
            self._client = MongoClient(
                self.mongo_uri,
                serverSelectionTimeoutMS=5000,
            )
        return self._client

    def _get_db(self) -> Any:
        return self._get_mongo_client()[self.mongo_db_name]

    def close(self) -> None:
        """Close owned MongoDB client connection if initialized."""
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
            self._client = None

    def get_borrower_metrics(self, loan_id: str) -> BorrowerFinancialMetrics | None:
        """Fetch structured Gold financial metrics for one loan_id via DuckDB SQL."""
        sql = f"""
            SELECT *
            FROM read_parquet('{self.borrower_metrics_glob}')
            WHERE loan_id = ?
            LIMIT 1
        """
        with duckdb.connect(":memory:") as con:
            rel = con.execute(sql, [loan_id])
            row = rel.fetchone()
            if row is None:
                return None
            columns = [desc[0] for desc in rel.description]
        record = dict(zip(columns, row, strict=True))
        return BorrowerFinancialMetrics(**record)

    def list_accounts(
        self,
        *,
        limit: int = 100,
        delinquent_only: bool = False,
        cohort: str | None = None,
        offset: int = 0,
    ) -> list[BorrowerFinancialMetrics]:
        """List structured borrower rows from DuckDB Gold Parquet."""
        clauses: list[str] = []
        params: list[Any] = []
        if delinquent_only:
            clauses.append("days_past_due > 0")
        if cohort:
            clauses.append("delinquency_cohort = ?")
            params.append(cohort)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT *
            FROM read_parquet('{self.borrower_metrics_glob}')
            {where_sql}
            ORDER BY days_past_due DESC, loan_balance DESC, loan_id ASC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with duckdb.connect(":memory:") as con:
            rel = con.execute(sql, params)
            rows = rel.fetchall()
            columns = [desc[0] for desc in rel.description]
        return [BorrowerFinancialMetrics(**dict(zip(columns, r, strict=True))) for r in rows]

    def list_cohort_summaries(self) -> list[dict[str, Any]]:
        """Query pre-aggregated Gold delinquency cohort metrics via DuckDB SQL."""
        sql = f"""
            SELECT *
            FROM read_parquet('{self.cohort_summary_glob}')
            ORDER BY avg_days_past_due ASC, risk_tier ASC
        """
        with duckdb.connect(":memory:") as con:
            rel = con.execute(sql)
            rows = rel.fetchall()
            columns = [desc[0] for desc in rel.description]
        return [dict(zip(columns, row, strict=True)) for row in rows]

    def get_operational_context(self, loan_id: str) -> BorrowerOperationalContext | None:
        """Fetch semi-structured call/dispute document for one loan_id from MongoDB."""
        doc = self._get_db()["borrower_ops"].find_one({"loan_id": loan_id})
        if doc is None:
            return None
        return BorrowerOperationalContext(**doc)

    def get_account_context(self, loan_id: str) -> AccountContext:
        """Join DuckDB Gold metrics and MongoDB operational context into AccountContext."""
        financial = self.get_borrower_metrics(loan_id)
        if financial is None:
            raise AccountNotFoundError(
                f"Loan '{loan_id}' not found in DuckDB Gold metrics ({self.borrower_metrics_glob})."
            )
        operational = self.get_operational_context(loan_id)
        if operational is None:
            raise AccountNotFoundError(
                f"Loan '{loan_id}' not found in MongoDB collection 'borrower_ops'."
            )
        return AccountContext(financial=financial, operational=operational)

    def save_decision_audit(
        self,
        decision: FinalComplianceDecision,
        *,
        extra_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Persist an auditable FinalComplianceDecision record to MongoDB decision_audit_log."""
        payload = decision.model_dump(mode="json")
        # Duplicate top-level created_at to match index field from Phase 1 Gold schema
        payload["created_at"] = decision.decided_at
        if extra_metadata:
            payload.update(extra_metadata)

        collection = self._get_db()["decision_audit_log"]
        collection.create_index([("loan_id", ASCENDING)], name="loan_id_1")
        result = collection.insert_one(payload)
        return str(result.inserted_id)

    def get_audit_history(self, loan_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Retrieve past compliance decision audit records for one loan_id."""
        cursor = (
            self._get_db()["decision_audit_log"]
            .find({"loan_id": loan_id})
            .sort([("created_at", DESCENDING)])
            .limit(limit)
        )
        records: list[dict[str, Any]] = []
        for doc in cursor:
            cleaned = dict(doc)
            if "_id" in cleaned:
                cleaned["_id"] = str(cleaned["_id"])
            records.append(cleaned)
        return records

    def ping(self) -> dict[str, Any]:
        """Health-check DuckDB Gold Parquet visibility and MongoDB connectivity."""
        with duckdb.connect(":memory:") as con:
            gold_count = int(
                con.execute(
                    f"SELECT COUNT(*) FROM read_parquet('{self.borrower_metrics_glob}')"
                ).fetchone()[0]
            )
        self._get_mongo_client().admin.command("ping")
        ops_count = int(self._get_db()["borrower_ops"].count_documents({}))
        audit_count = int(self._get_db()["decision_audit_log"].count_documents({}))
        return {
            "duckdb_gold_accounts": gold_count,
            "mongodb_borrower_ops": ops_count,
            "mongodb_audit_logs": audit_count,
        }

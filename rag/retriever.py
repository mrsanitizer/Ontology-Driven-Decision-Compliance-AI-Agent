"""Collections policy parser and NumPy cosine-similarity RAG retriever."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from dotenv import load_dotenv

from ontology.schema import AccountContext, PolicyCitation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = PROJECT_ROOT / "policies" / "collections_policy.md"
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "rag_cache" / "policy_embeddings.npz"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

_SECTION_HEADING_RE = re.compile(r"^##\s+(§\d+)\s+(.+?)\s*$")


class EmbeddingsClient(Protocol):
    """Minimal structural interface satisfied by GoogleGenerativeAIEmbeddings and test doubles."""

    def embed_documents(
        self,
        texts: list[str],
        *,
        task_type: str | None = None,
        titles: list[str] | None = None,
    ) -> list[list[float]]: ...

    def embed_query(
        self,
        text: str,
        *,
        task_type: str | None = None,
    ) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class PolicySection:
    """Single parsed `## §N` section from the collections policy manual."""

    section_id: str
    title: str
    body: str

    @property
    def document_text(self) -> str:
        """Full section text used for embedding generation."""
        return f"{self.section_id} {self.title}\n\n{self.body}".strip()


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D matrix row-wise with zero-norm protection."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector with zero-norm protection."""
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        return vector
    return vector / norm


def parse_policy_sections(policy_path: Path | str = DEFAULT_POLICY_PATH) -> list[PolicySection]:
    """Parse structured `## §N Title` sections from a markdown policy manual."""
    path = Path(policy_path)
    if not path.exists():
        raise FileNotFoundError(f"Policy manual not found at {path}")

    raw_text = path.read_text(encoding="utf-8")
    sections: list[PolicySection] = []
    current_id: str | None = None
    current_title: str | None = None
    body_lines: list[str] = []

    for line in raw_text.splitlines():
        match = _SECTION_HEADING_RE.match(line)
        if match:
            if current_id is not None and current_title is not None:
                sections.append(
                    PolicySection(
                        section_id=current_id,
                        title=current_title,
                        body="\n".join(body_lines).strip(),
                    )
                )
            current_id = match.group(1).strip()
            current_title = match.group(2).strip()
            body_lines = []
        elif current_id is not None:
            # Stop horizontal separators cleanly from trailing clutter
            if line.strip() != "---":
                body_lines.append(line)

    if current_id is not None and current_title is not None:
        sections.append(
            PolicySection(
                section_id=current_id,
                title=current_title,
                body="\n".join(body_lines).strip(),
            )
        )

    if not sections:
        raise ValueError(f"No '## §N Title' policy sections found in {path}")
    return sections


def build_account_query(account: AccountContext) -> str:
    """Construct a focused semantic retrieval query from joined account state."""
    fin = account.financial
    op = account.operational
    latest_note = op.recent_notes[0].note if op.recent_notes else "No recent interaction notes."

    return (
        f"Loan servicing policy for status={fin.loan_status}, "
        f"delinquency_cohort={fin.delinquency_cohort.value}, "
        f"days_past_due={fin.days_past_due}, loan_balance=${fin.loan_balance:.2f}, "
        f"risk_tier={fin.risk_tier.value}, propensity_to_pay={fin.propensity_to_pay:.2f}, "
        f"settlement_eligible={fin.settlement_eligible}, has_hardship={fin.has_hardship}, "
        f"dispute_status={op.dispute_status.value}, has_active_dispute={op.has_active_dispute}, "
        f"calls_last_7d={op.calls_last_7d}, preferred_channel={op.preferred_channel.value}. "
        f"Latest borrower note: {latest_note}"
    )


class PolicyRetriever:
    """Embeds policy sections via Gemini API, caches vectors on disk, and runs cosine top-k search."""

    def __init__(
        self,
        policy_path: Path | str = DEFAULT_POLICY_PATH,
        cache_path: Path | str | None = DEFAULT_CACHE_PATH,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedder: EmbeddingsClient | None = None,
    ) -> None:
        self.policy_path = Path(policy_path)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.model_name = model_name
        self._embedder = embedder

        self.sections: list[PolicySection] = parse_policy_sections(self.policy_path)
        self._policy_hash = hashlib.sha256(self.policy_path.read_bytes()).hexdigest()
        self._matrix: np.ndarray | None = None

    def _get_embedder(self) -> EmbeddingsClient:
        """Lazily initialize GoogleGenerativeAIEmbeddings using GOOGLE_API_KEY."""
        if self._embedder is not None:
            return self._embedder

        load_dotenv(PROJECT_ROOT / ".env")
        if not os.getenv("GOOGLE_API_KEY"):
            raise EnvironmentError(
                "GOOGLE_API_KEY is missing. Set it in .env or environment variables "
                "before calling PolicyRetriever with Gemini embeddings."
            )

        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self._embedder = GoogleGenerativeAIEmbeddings(model=self.model_name)
        return self._embedder

    def _load_cached_matrix(self) -> np.ndarray | None:
        """Load cached normalized embeddings if policy hash, model, and section count match."""
        if self.cache_path is None or not self.cache_path.exists():
            return None

        with np.load(self.cache_path, allow_pickle=False) as cached:
            cached_hash = str(cached["policy_hash"].item()) if "policy_hash" in cached else ""
            cached_model = str(cached["model_name"].item()) if "model_name" in cached else ""
            if cached_hash != self._policy_hash or cached_model != self.model_name:
                return None

            matrix = np.asarray(cached["embeddings"], dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] != len(self.sections):
                return None
            return _normalize_rows(matrix)

    def _save_cached_matrix(self, matrix: np.ndarray) -> None:
        """Persist normalized section embeddings and lineage metadata to disk."""
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.cache_path,
            embeddings=matrix.astype(np.float32),
            section_ids=np.array([s.section_id for s in self.sections]),
            titles=np.array([s.title for s in self.sections]),
            policy_hash=np.array(self._policy_hash),
            model_name=np.array(self.model_name),
        )

    def _ensure_index(self, *, force_refresh: bool = False) -> np.ndarray:
        """Return normalized [N, D] matrix of policy section embeddings."""
        if self._matrix is not None and not force_refresh:
            return self._matrix

        if not force_refresh:
            loaded = self._load_cached_matrix()
            if loaded is not None:
                self._matrix = loaded
                return self._matrix

        embedder = self._get_embedder()
        texts = [section.document_text for section in self.sections]
        titles = [f"{section.section_id} {section.title}" for section in self.sections]
        raw_vectors = embedder.embed_documents(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            titles=titles,
        )
        matrix = _normalize_rows(np.asarray(raw_vectors, dtype=np.float32))
        self._save_cached_matrix(matrix)
        self._matrix = matrix
        return self._matrix

    def warm_cache(self, *, force_refresh: bool = False) -> Path | None:
        """Precompute and persist section embeddings to the disk cache."""
        self._ensure_index(force_refresh=force_refresh)
        return self.cache_path

    def retrieve(self, query: str, top_k: int = 3) -> list[PolicyCitation]:
        """Return top-k policy sections ranked by NumPy cosine similarity."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip():
            raise ValueError("query must not be empty")

        matrix = self._ensure_index()
        query_vec = np.asarray(
            self._get_embedder().embed_query(query, task_type="RETRIEVAL_QUERY"),
            dtype=np.float32,
        )
        if query_vec.ndim != 1 or query_vec.shape[0] != matrix.shape[1]:
            raise ValueError(
                f"Query embedding dimension {query_vec.shape} does not match index {matrix.shape}"
            )

        norm_query = _normalize_vector(query_vec)
        scores = matrix @ norm_query
        limit = min(top_k, len(self.sections))
        top_indices = np.argsort(scores)[::-1][:limit]

        citations: list[PolicyCitation] = []
        for idx in top_indices:
            section = self.sections[int(idx)]
            clamped_score = float(np.clip(scores[int(idx)], 0.0, 1.0))
            citations.append(
                PolicyCitation(
                    section_id=section.section_id,
                    title=section.title,
                    excerpt=section.body,
                    similarity_score=round(clamped_score, 6),
                )
            )
        return citations

    def retrieve_for_account(
        self, account: AccountContext, top_k: int = 3
    ) -> list[PolicyCitation]:
        """Build an account query and retrieve top-k matching policy sections."""
        return self.retrieve(build_account_query(account), top_k=top_k)

"""Cosine-similarity policy RAG retriever backed by Gemini embeddings."""

from rag.retriever import (
    DEFAULT_CACHE_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_POLICY_PATH,
    PolicyRetriever,
    PolicySection,
    build_account_query,
    parse_policy_sections,
)

__all__ = [
    "DEFAULT_CACHE_PATH",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_POLICY_PATH",
    "PolicyRetriever",
    "PolicySection",
    "build_account_query",
    "parse_policy_sections",
]

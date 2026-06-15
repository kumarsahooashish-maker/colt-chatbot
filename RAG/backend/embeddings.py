"""
backend/embeddings.py

Single source of truth for embedding construction in the Colt RAG chatbot.

Why this exists:
  * The SAME embedding model must encode the `documents` collection, the
    `conversations` (memory) collection, AND every incoming query. If any of
    those three diverge, retrieval silently degrades. Building embeddings here
    and importing this everywhere guarantees they stay in lockstep.
  * Switching models is a one-line config change (settings.embedding_model),
    but remember: a model change invalidates every existing vector. You MUST
    delete chroma_db/ and re-ingest.

Migration note (MiniLM -> bge-small-en-v1.5):
  - Both are 384-dim, so no Chroma dimension conflict, but vectors are still
    model-incompatible -> wipe and re-ingest.
  - bge v1.5 benefits from a query-side instruction prefix (queries only).
"""
from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from backend.config import settings


# Models whose query side benefits from an instruction prefix.
# Passages are embedded as-is; ONLY the query receives the prefix.
_QUERY_INSTRUCTIONS = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class InstructionAwareEmbeddings(Embeddings):
    """Wraps a base Embeddings model and prepends a query instruction to
    queries only (never to documents). Transparent drop-in for langchain-chroma:
    it calls embed_documents() on add and embed_query() on search."""

    def __init__(self, base: Embeddings, query_instruction: str = "") -> None:
        self._base = base
        self._q = query_instruction

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._base.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        prompt = f"{self._q}{text}" if self._q else text
        return self._base.embed_query(prompt)


# Cache a single instance per process so the model loads once.
_EMBEDDINGS: Embeddings | None = None


def build_embeddings() -> Embeddings:
    """Return the process-wide embedding model. Imported and called in
    chroma_store.py for BOTH the documents and conversations collections."""
    global _EMBEDDINGS
    if _EMBEDDINGS is not None:
        return _EMBEDDINGS

    base = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        # bge REQUIRES L2-normalized vectors for cosine similarity (Chroma's
        # metric here). Safe for MiniLM too.
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )

    instruction = ""
    if getattr(settings, "embedding_use_query_instruction", True):
        instruction = _QUERY_INSTRUCTIONS.get(settings.embedding_model, "")

    _EMBEDDINGS = InstructionAwareEmbeddings(base, instruction)
    return _EMBEDDINGS
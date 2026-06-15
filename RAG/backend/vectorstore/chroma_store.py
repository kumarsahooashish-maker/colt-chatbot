import logging
import re
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from backend.config import settings
from backend.embeddings import build_embeddings

logger = logging.getLogger(__name__)

_CHROMA_MAX_BATCH = 5000

_reranker = None  # sentence_transformers.CrossEncoder — loaded lazily; False if unavailable


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

def get_embeddings() -> Embeddings:
    """Delegates to the central factory in backend.embeddings.

    This guarantees the `documents` collection, the `conversations` (memory)
    collection, and query-time encoding all use the SAME model instance —
    and, for bge models, that the query-side instruction prefix is applied.
    The factory memoizes, so the model loads only once per process.
    """
    return build_embeddings()


# ---------------------------------------------------------------------------
# Cross-encoder reranker (optional)
# ---------------------------------------------------------------------------

def _get_reranker():
    """Return a CrossEncoder instance, or None if unavailable/disabled."""
    global _reranker
    if _reranker is None and settings.use_reranker:
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading reranker model: %s", settings.reranker_model)
            _reranker = CrossEncoder(settings.reranker_model)
            logger.info("Reranker ready")
        except Exception as exc:
            logger.warning("Reranker unavailable (%s) — falling back to RRF-only ranking", exc)
            _reranker = False
    return _reranker if _reranker else None


# ---------------------------------------------------------------------------
# BM25 sparse index
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


class BM25Index:
    """In-memory BM25 index built lazily from a ChromaDB collection."""

    def __init__(self) -> None:
        self._corpus: List[Document] = []
        self._bm25 = None
        self._built = False

    def build_from_collection(self, collection) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning("rank-bm25 not installed — BM25 retrieval disabled")
            return

        try:
            logger.info("Building BM25 index …")
            result = collection.get(include=["documents", "metadatas"])
            texts = result.get("documents") or []
            metas = result.get("metadatas") or []

            self._corpus = [
                Document(page_content=t, metadata=m or {})
                for t, m in zip(texts, metas)
                if t
            ]
            if not self._corpus:
                logger.warning("BM25 index: collection is empty — skipping")
                return

            tokenized = [_tokenize(d.page_content) for d in self._corpus]
            self._bm25 = BM25Okapi(tokenized)
            self._built = True
            logger.info("BM25 index built with %d documents", len(self._corpus))
        except Exception as exc:
            logger.warning("BM25 index build failed: %s", exc)

    def search(self, query: str, k: int = 15) -> List[Document]:
        if not self._built or self._bm25 is None:
            return []
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self._corpus[i] for i in top_idx if scores[i] > 0]

    def invalidate(self) -> None:
        self._built = False
        self._bm25 = None
        self._corpus = []


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def _reciprocal_rank_fusion(
    result_lists: List[List[Document]], rrf_k: int = 60
) -> List[Document]:
    scores: dict = {}
    doc_map: dict = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = hash(doc.page_content[:300])
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            doc_map[key] = doc
    sorted_keys = sorted(scores, key=lambda k_: scores[k_], reverse=True)
    return [doc_map[k_] for k_ in sorted_keys]


# ---------------------------------------------------------------------------
# ChromaStore
# ---------------------------------------------------------------------------

class ChromaStore:
    """LangChain Chroma wrapper with hybrid (BM25 + dense) retrieval and reranking."""

    def __init__(self, collection_name: str) -> None:
        self.collection_name = collection_name
        self._store: Optional[Chroma] = None
        self._bm25 = BM25Index()

    @property
    def store(self) -> Chroma:
        if self._store is None:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=get_embeddings(),
                persist_directory=settings.chroma_persist_dir,
            )
        return self._store

    def add_documents(self, docs: List[Document]) -> None:
        for i in range(0, len(docs), _CHROMA_MAX_BATCH):
            batch = docs[i : i + _CHROMA_MAX_BATCH]
            self.store.add_documents(batch)
            logger.info(
                "[%s] Ingested batch %d–%d / %d",
                self.collection_name, i + 1, i + len(batch), len(docs),
            )
        self._bm25.invalidate()
        logger.info("[%s] Done — %d documents total", self.collection_name, len(docs))

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        return self.store.similarity_search(query, k=k)

    def hybrid_search(self, query: str, k: int = 5) -> List[Document]:
        """BM25 + dense retrieval fused via RRF, then cross-encoder reranked."""
        bm25_k = settings.hybrid_bm25_candidates
        dense_k = settings.hybrid_dense_candidates

        # Ensure BM25 index is ready
        if not self._bm25._built:
            self._bm25.build_from_collection(self.store._collection)

        # Dense retrieval
        try:
            dense_docs = self.store.similarity_search(query, k=dense_k)
        except Exception as exc:
            logger.warning("Dense retrieval failed: %s", exc)
            dense_docs = []

        # BM25 sparse retrieval
        bm25_docs = self._bm25.search(query, k=bm25_k)

        if not dense_docs and not bm25_docs:
            return []

        # Fuse results
        result_lists = [l for l in [dense_docs, bm25_docs] if l]
        if len(result_lists) > 1:
            fused = _reciprocal_rank_fusion(result_lists)
        else:
            fused = result_lists[0]

        # Pool candidates for reranking (3× final k, minimum 15)
        candidates = fused[: max(k * 3, 15)]

        # Cross-encoder reranking
        reranker = _get_reranker()
        if reranker and candidates:
            try:
                pairs = [[query, d.page_content] for d in candidates]
                scores = reranker.predict(pairs)
                ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
                logger.info(
                    "Hybrid search: %d BM25, %d dense → %d fused → %d reranked",
                    len(bm25_docs), len(dense_docs), len(fused), k,
                )
                return [doc for _, doc in ranked[:k]]
            except Exception as exc:
                logger.warning("Reranking failed (%s) — using RRF order", exc)

        return candidates[:k]

    def as_retriever(self, k: int = 5):
        return self.store.as_retriever(search_kwargs={"k": k})

    def count(self) -> int:
        return self.store._collection.count()


# ---------------------------------------------------------------------------
# Singletons
# ---------------------------------------------------------------------------

_doc_store: Optional[ChromaStore] = None
_mem_store: Optional[ChromaStore] = None


def get_doc_store() -> ChromaStore:
    global _doc_store
    if _doc_store is None:
        _doc_store = ChromaStore(settings.docs_collection)
    return _doc_store


def get_mem_store() -> ChromaStore:
    global _mem_store
    if _mem_store is None:
        _mem_store = ChromaStore(settings.memory_collection)
    return _mem_store
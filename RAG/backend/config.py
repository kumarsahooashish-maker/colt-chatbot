from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    google_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.1

    # Embeddings  ── CHANGED
    embedding_model: str = "BAAI/bge-small-en-v1.5"   # was all-MiniLM-L6-v2
    embedding_use_query_instruction: bool = True       # bge wants a query-side prefix

    # ChromaDB
    chroma_persist_dir: str = str(BASE_DIR / "chroma_db")
    docs_collection: str = "documents"
    memory_collection: str = "conversations"

    # RAG retrieval
    retrieval_top_k: int = 5
    memory_top_k: int = 3

    # Hybrid search / reranker
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hybrid_bm25_candidates: int = 15   # BM25 pre-fetch count
    hybrid_dense_candidates: int = 15  # Dense pre-fetch count

    # Chunking  ── CHANGED
    chunk_strategy: str = "recursive"   # "recursive" | "semantic"
    chunk_size: int = 800
    chunk_overlap: int = 100
    # semantic-only knobs (ignored when chunk_strategy="recursive"):
    semantic_breakpoint_type: str = "percentile"   # percentile | standard_deviation | interquartile | gradient
    semantic_breakpoint_amount: float = 95.0
    semantic_max_chars: int = 1500                 # hard cap so no chunk exceeds the token window

    # SQLite persistence
    db_url: str = f"sqlite:///{BASE_DIR / 'sessions.db'}"

    # Server
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
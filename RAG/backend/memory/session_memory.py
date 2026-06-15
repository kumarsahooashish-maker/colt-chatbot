import logging
from datetime import datetime
from typing import List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.documents import Document
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from backend.config import settings
from backend.vectorstore.chroma_store import get_mem_store

logger = logging.getLogger(__name__)

Base = declarative_base()
engine = create_engine(settings.db_url, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


class ChatSession(Base):
    __tablename__ = "sessions"

    id = Column(String, primary_key=True)
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)


class ChatMessage(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, ForeignKey("sessions.id"), nullable=False)
    role = Column(String, nullable=False)  # "human" | "ai"
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created (SQLite)")


# ---------------------------------------------------------------------------
# Session CRUD
# ---------------------------------------------------------------------------

def create_session(session_id: str, title: str = "New Chat") -> dict:
    db = SessionLocal()
    try:
        row = ChatSession(id=session_id, title=title)
        db.add(row)
        db.commit()
        return _session_to_dict(row)
    finally:
        db.close()


def get_session(session_id: str) -> Optional[dict]:
    db = SessionLocal()
    try:
        row = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        return _session_to_dict(row) if row else None
    finally:
        db.close()


def list_sessions() -> List[dict]:
    db = SessionLocal()
    try:
        rows = db.query(ChatSession).order_by(ChatSession.updated_at.desc()).all()
        return [_session_to_dict(r) for r in rows]
    finally:
        db.close()


def update_session_title(session_id: str, title: str) -> None:
    db = SessionLocal()
    try:
        db.query(ChatSession).filter(ChatSession.id == session_id).update(
            {"title": title, "updated_at": datetime.utcnow()}
        )
        db.commit()
    finally:
        db.close()


def _session_to_dict(row: ChatSession) -> dict:
    return {
        "id": row.id,
        "title": row.title,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


# ---------------------------------------------------------------------------
# Message CRUD
# ---------------------------------------------------------------------------

def save_message(session_id: str, role: str, content: str) -> None:
    db = SessionLocal()
    try:
        db.add(ChatMessage(session_id=session_id, role=role, content=content))
        db.query(ChatSession).filter(ChatSession.id == session_id).update(
            {"updated_at": datetime.utcnow()}
        )
        db.commit()
    finally:
        db.close()


def get_messages(session_id: str, limit: int = 20) -> List[BaseMessage]:
    db = SessionLocal()
    try:
        rows = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
            .limit(limit)
            .all()
        )
        result = []
        for r in rows:
            if r.role == "human":
                result.append(HumanMessage(content=r.content))
            else:
                result.append(AIMessage(content=r.content))
        return result
    finally:
        db.close()


def get_messages_as_dicts(session_id: str, limit: int = 100) -> List[dict]:
    db = SessionLocal()
    try:
        rows = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
            .limit(limit)
            .all()
        )
        return [{"role": r.role, "content": r.content} for r in rows]
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Semantic memory — stores conversation turns for cross-session recall
# ---------------------------------------------------------------------------

def index_turn_in_memory(session_id: str, query: str, response: str) -> None:
    mem_store = get_mem_store()
    content = f"User: {query}\nAssistant: {response}"
    doc = Document(
        page_content=content,
        metadata={
            "session_id": session_id,
            "timestamp": datetime.utcnow().isoformat(),
        },
    )
    mem_store.add_documents([doc])


def retrieve_relevant_memories(query: str, k: Optional[int] = None) -> List[str]:
    """Semantic search over past conversation turns across all sessions."""
    k = k or settings.memory_top_k
    mem_store = get_mem_store()
    try:
        if mem_store.count() == 0:
            return []
        docs = mem_store.similarity_search(query, k=k)
        return [d.page_content for d in docs]
    except Exception as exc:
        logger.warning("Memory retrieval failed: %s", exc)
        return []

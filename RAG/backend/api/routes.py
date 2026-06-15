import json
import logging
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.api.schemas import (
    ChatRequest,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    MessageResponse,
    SessionCreate,
    SessionRename,
    SessionResponse,
)
from backend.graph.rag_graph import get_graph, initial_state
from backend.ingestion.document_loader import ingest
from backend.memory.session_memory import (
    create_session,
    get_messages_as_dicts,
    get_session,
    list_sessions,
    update_session_title,
)
from backend.vectorstore.chroma_store import get_doc_store, get_mem_store

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

@router.post("/sessions", response_model=SessionResponse)
def create_new_session(body: SessionCreate):
    session_id = str(uuid.uuid4())
    data = create_session(session_id, body.title)
    return SessionResponse(**data)


@router.get("/sessions", response_model=list[SessionResponse])
def get_all_sessions():
    return [SessionResponse(**s) for s in list_sessions()]


@router.patch("/sessions/{session_id}", response_model=SessionResponse)
def rename_session(session_id: str, body: SessionRename):
    if not get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    update_session_title(session_id, body.title.strip())
    updated = get_session(session_id)
    return SessionResponse(**updated)


@router.get("/sessions/{session_id}/messages", response_model=list[MessageResponse])
def get_session_messages(session_id: str):
    if not get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    msgs = get_messages_as_dicts(session_id, limit=200)
    return [MessageResponse(**m) for m in msgs]


# ---------------------------------------------------------------------------
# Streaming chat  (SSE: text/event-stream)
# ---------------------------------------------------------------------------

@router.post("/chat/stream")
async def chat_stream(body: ChatRequest):
    if not get_session(body.session_id):
        create_session(body.session_id)

    graph = get_graph()
    state = initial_state(body.session_id, body.query)

    async def event_generator():
        sources: list = []
        try:
            async for event in graph.astream_events(state, version="v2"):
                kind = event.get("event")

                # Capture sources from the retrieve_context node output
                if kind == "on_chain_end":
                    output = event["data"].get("output") or {}
                    if isinstance(output, dict) and "sources" in output:
                        sources = output["sources"]

                # Stream LLM tokens
                if kind == "on_chat_model_stream":
                    chunk = event["data"].get("chunk")
                    token = getattr(chunk, "content", "") if chunk else ""
                    if token:
                        yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        except Exception as exc:
            logger.error(
                "Streaming error for session %s: %s", body.session_id, exc, exc_info=True
            )
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
        finally:
            # Emit sources before closing the stream
            yield f"data: {json.dumps({'type': 'sources', 'content': sources})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Document ingestion
# ---------------------------------------------------------------------------

@router.post("/ingest", response_model=IngestResponse)
def ingest_documents(body: IngestRequest):
    try:
        n = ingest(body.source_path, get_doc_store())
        return IngestResponse(
            chunks_added=n,
            message=f"Successfully ingested {n} chunks from '{body.source_path}'",
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse)
def health():
    try:
        docs = get_doc_store().count()
    except Exception:
        docs = -1
    try:
        mem = get_mem_store().count()
    except Exception:
        mem = -1
    return HealthResponse(status="ok", docs_indexed=docs, memory_turns=mem)

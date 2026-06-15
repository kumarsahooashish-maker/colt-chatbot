"""
LangGraph RAG state machine.

Flow per turn:
  START → load_history → retrieve_memory → retrieve_context → generate → save_turn → END

- load_history    : pulls the last N messages from SQLite for this session
- retrieve_memory : semantic search over past turns (cross-session recall)
- retrieve_context: hybrid (BM25 + dense + reranker) retrieval from documents collection
- generate        : builds prompt with numbered citations and streams tokens via Gemini
- save_turn       : persists the exchange to SQLite + indexes it in memory ChromaDB
"""

import logging
from typing import List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from backend.config import settings
from backend.memory.session_memory import (
    create_session,
    get_messages,
    get_session,
    index_turn_in_memory,
    retrieve_relevant_memories,
    save_message,
)
from backend.vectorstore.chroma_store import get_doc_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class RAGState(TypedDict):
    session_id: str
    query: str
    chat_history: List[BaseMessage]
    context: List[str]         # page_content strings from retrieval
    sources: List[dict]        # [{"url": ..., "title": ...}] unique sources
    memories: List[str]        # relevant past conversation excerpts
    response: str


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        google_api_key=settings.google_api_key,
    )


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM = """\
You are a compliance assistant for Colt Technology Services, specialising in \
regulatory frameworks including CMA (Competition and Markets Authority), EDPB \
(European Data Protection Board), and OFCOM regulations.

Answer questions accurately using ONLY the information in the retrieved context \
below. If the context does not contain enough information to answer confidently, \
say so explicitly rather than guessing.

When referencing information, cite the source by its number in square brackets, \
e.g. [1] or [2]. Only cite sources whose content you actually used.

{memory_section}
--- Retrieved Sources ---
{sources_list}

--- Knowledge Base Context ---
{context}
"""


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def load_history_node(state: RAGState) -> dict:
    sid = state["session_id"]
    if not get_session(sid):
        create_session(sid)
    history = get_messages(sid, limit=10)
    return {"chat_history": history}


def retrieve_memory_node(state: RAGState) -> dict:
    memories = retrieve_relevant_memories(state["query"])
    return {"memories": memories}


def retrieve_context_node(state: RAGState) -> dict:
    doc_store = get_doc_store()
    try:
        docs = doc_store.hybrid_search(state["query"], k=settings.retrieval_top_k)
        context = [d.page_content for d in docs]

        # Deduplicate sources preserving retrieval order
        sources: List[dict] = []
        seen: set = set()
        for d in docs:
            url = d.metadata.get("url", "")
            title = d.metadata.get("title", "") or d.metadata.get("source", "Unknown")
            key = url if url else title
            if key and key not in seen:
                sources.append({"url": url, "title": title})
                seen.add(key)
    except Exception as exc:
        logger.error("RAG retrieval failed: %s", exc)
        context = []
        sources = []

    return {"context": context, "sources": sources}


async def generate_node(state: RAGState) -> dict:
    context_block = (
        "\n\n---\n\n".join(state.get("context", []))
        or "No relevant documents found."
    )

    # Build numbered source list for the prompt
    sources = state.get("sources", [])
    if sources:
        lines = []
        for i, s in enumerate(sources, 1):
            title = s.get("title", "Unknown")
            url = s.get("url", "")
            lines.append(f"[{i}] {title}" + (f" — {url}" if url else ""))
        sources_list = "\n".join(lines)
    else:
        sources_list = "No specific sources retrieved."

    memory_section = ""
    if state.get("memories"):
        excerpts = "\n\n".join(state["memories"])
        memory_section = f"--- Relevant past interactions ---\n{excerpts}\n"

    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{query}"),
    ])

    chain = prompt | _get_llm()

    result = await chain.ainvoke({
        "context": context_block,
        "sources_list": sources_list,
        "memory_section": memory_section,
        "chat_history": state.get("chat_history", []),
        "query": state["query"],
    })

    return {"response": result.content}


def save_turn_node(state: RAGState) -> dict:
    sid = state["session_id"]
    save_message(sid, "human", state["query"])
    save_message(sid, "ai", state["response"])
    index_turn_in_memory(sid, state["query"], state["response"])
    return {}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def _build_graph():
    g = StateGraph(RAGState)

    g.add_node("load_history", load_history_node)
    g.add_node("retrieve_memory", retrieve_memory_node)
    g.add_node("retrieve_context", retrieve_context_node)
    g.add_node("generate", generate_node)
    g.add_node("save_turn", save_turn_node)

    g.add_edge(START, "load_history")
    g.add_edge("load_history", "retrieve_memory")
    g.add_edge("retrieve_memory", "retrieve_context")
    g.add_edge("retrieve_context", "generate")
    g.add_edge("generate", "save_turn")
    g.add_edge("save_turn", END)

    return g.compile()


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = _build_graph()
        logger.info("LangGraph RAG graph compiled")
    return _graph


# ---------------------------------------------------------------------------
# Helpers for the streaming route
# ---------------------------------------------------------------------------

def initial_state(session_id: str, query: str) -> RAGState:
    return RAGState(
        session_id=session_id,
        query=query,
        chat_history=[],
        context=[],
        sources=[],
        memories=[],
        response="",
    )

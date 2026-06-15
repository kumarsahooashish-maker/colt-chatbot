"""
Streamlit frontend — Colt Compliance Chatbot.

Requires the FastAPI backend running at http://localhost:8000.
Start it with: uvicorn backend.main:app --reload
"""

import json
from typing import Generator

import requests
import streamlit as st

API_BASE = "http://localhost:8000/api/v1"

st.set_page_config(
    page_title="Colt Compliance Chatbot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* Sidebar branding */
    .colt-header { font-size: 1.3rem; font-weight: 700; color: #E8231A; }
    .colt-sub    { font-size: 0.78rem; color: #888; margin-top: -6px; }

    /* Session buttons — left-align text */
    div[data-testid="stButton"] > button {
        text-align: left !important;
        justify-content: flex-start !important;
    }

    /* Thread ID badge */
    .thread-badge {
        display: inline-block;
        font-size: 0.70rem;
        color: #888;
        font-family: monospace;
        margin-top: 2px;
    }

    /* Sources section */
    .sources-header {
        font-size: 0.78rem;
        font-weight: 600;
        color: #555;
        margin-top: 10px;
        margin-bottom: 4px;
    }
    .source-row {
        font-size: 0.82rem;
        margin: 3px 0;
    }
    .source-row a {
        color: #E8231A;
        text-decoration: none;
    }
    .source-row a:hover { text-decoration: underline; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _get(path: str):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach backend — is `uvicorn backend.main:app` running?")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def _post(path: str, body: dict):
    try:
        r = requests.post(f"{API_BASE}{path}", json=body, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach backend — is `uvicorn backend.main:app` running?")
        return None
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def _patch(path: str, body: dict):
    try:
        r = requests.patch(f"{API_BASE}{path}", json=body, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Rename failed: {exc}")
        return None


def _thread_id(session_id: str) -> str:
    """Return a short, human-readable thread identifier from a UUID."""
    return f"Thread-{session_id[:8].upper()}"


def stream_response(session_id: str, query: str, sources_out: list) -> Generator[str, None, None]:
    """Yield LLM tokens from the SSE stream; populate sources_out in-place."""
    with requests.post(
        f"{API_BASE}/chat/stream",
        json={"session_id": session_id, "query": query},
        stream=True,
        timeout=120,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line if isinstance(raw_line, str) else raw_line.decode("utf-8")
            if not line.startswith("data: "):
                continue
            payload = json.loads(line[6:])
            if payload["type"] == "token":
                yield payload["content"]
            elif payload["type"] == "sources":
                sources_out.extend(payload.get("content", []))
            elif payload["type"] == "error":
                raise RuntimeError(payload["content"])
            elif payload["type"] == "done":
                break


# ---------------------------------------------------------------------------
# Session state bootstrap
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "session_title" not in st.session_state:
    st.session_state.session_title = ""
if "messages" not in st.session_state:
    st.session_state.messages = []
if "editing_session_id" not in st.session_state:
    st.session_state.editing_session_id = None


# ---------------------------------------------------------------------------
# Sidebar — session management + tooling
# ---------------------------------------------------------------------------

with st.sidebar:
    # Branding
    st.markdown('<p class="colt-header">🛡️ Colt Compliance Chatbot</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="colt-sub">Powered by LangGraph · ChromaDB · Gemini</p>',
        unsafe_allow_html=True,
    )
    st.divider()

    # New Chat
    if st.button("＋ New Chat", use_container_width=True, type="primary"):
        data = _post("/sessions", {"title": "New Chat"})
        if data:
            st.session_state.session_id = data["id"]
            st.session_state.session_title = data["title"]
            st.session_state.messages = []
            st.session_state.editing_session_id = None
            st.rerun()

    st.subheader("Recent Sessions")
    sessions = _get("/sessions") or []

    if not sessions:
        st.caption("No sessions yet — click **＋ New Chat** to begin.")

    for s in sessions:
        sid = s["id"]
        is_active = sid == st.session_state.session_id
        is_editing = st.session_state.editing_session_id == sid

        if is_editing:
            # Inline rename form
            new_title = st.text_input(
                "Rename",
                value=s["title"],
                key=f"rename_input_{sid}",
                label_visibility="collapsed",
            )
            col_save, col_cancel = st.columns(2)
            with col_save:
                if st.button("✓ Save", key=f"save_{sid}", use_container_width=True):
                    if new_title.strip():
                        result = _patch(f"/sessions/{sid}", {"title": new_title.strip()})
                        if result:
                            if is_active:
                                st.session_state.session_title = new_title.strip()
                    st.session_state.editing_session_id = None
                    st.rerun()
            with col_cancel:
                if st.button("✗ Cancel", key=f"cancel_{sid}", use_container_width=True):
                    st.session_state.editing_session_id = None
                    st.rerun()
        else:
            col_title, col_edit = st.columns([5, 1])
            with col_title:
                label = f"{'▶  ' if is_active else '    '}{s['title']}"
                if st.button(label, key=sid, use_container_width=True):
                    st.session_state.session_id = sid
                    st.session_state.session_title = s["title"]
                    raw_msgs = _get(f"/sessions/{sid}/messages") or []
                    st.session_state.messages = raw_msgs
                    st.session_state.editing_session_id = None
                    st.rerun()
            with col_edit:
                if st.button("✏️", key=f"edit_{sid}", help="Rename this session"):
                    st.session_state.editing_session_id = sid
                    st.rerun()
            # Thread ID badge beneath the session row
            st.markdown(
                f'<span class="thread-badge">🔖 {_thread_id(sid)}</span>',
                unsafe_allow_html=True,
            )

    st.divider()

    with st.expander("Ingest Documents"):
        st.caption("Add files to the knowledge base.")
        src = st.text_input(
            "File or folder path",
            placeholder=r"C:\path\to\file.txt  or  /path/to/folder",
            key="ingest_path",
        )
        if st.button("Ingest", disabled=not src, use_container_width=True):
            with st.spinner("Chunking and embedding …"):
                result = _post("/ingest", {"source_path": src})
            if result:
                st.success(result["message"])

    with st.expander("System Health"):
        if st.button("Refresh", use_container_width=True):
            h = _get("/health")
            if h:
                st.metric("Docs indexed", h["docs_indexed"])
                st.metric("Memory turns", h["memory_turns"])


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

if not st.session_state.session_id:
    st.markdown("## Welcome to the Colt Compliance Chatbot")
    st.markdown(
        "This chatbot answers questions about regulatory frameworks — "
        "CMA, EDPB, OFCOM, and more — using your ingested documents.\n\n"
        "It uses **hybrid retrieval** (BM25 + dense vector search) with "
        "**cross-encoder reranking** for accurate results, and remembers "
        "relevant past conversations.\n\n"
        "**Get started:** click **＋ New Chat** in the sidebar."
    )
    st.stop()

col_chat_title, col_thread = st.columns([4, 1])
with col_chat_title:
    st.markdown(f"### {st.session_state.session_title or 'Chat'}")
with col_thread:
    st.markdown(
        f'<div style="text-align:right; padding-top:14px">'
        f'<span class="thread-badge">🔖 {_thread_id(st.session_state.session_id)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
st.divider()


def _render_sources(sources: list) -> None:
    """Render numbered, clickable source citations below an AI response."""
    if not sources:
        return
    rows_html = '<div class="sources-header">📎 References</div>'
    for i, s in enumerate(sources, 1):
        title = s.get("title") or "Source"
        url = s.get("url", "")
        if url:
            rows_html += (
                f'<div class="source-row">'
                f'<strong>[{i}]</strong> '
                f'<a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>'
                f'</div>'
            )
        else:
            rows_html += (
                f'<div class="source-row"><strong>[{i}]</strong> {title}</div>'
            )
    st.markdown(rows_html, unsafe_allow_html=True)


# Render existing history
for msg in st.session_state.messages:
    role = msg.get("role", "human")
    ui_role = "user" if role == "human" else "assistant"
    with st.chat_message(ui_role):
        st.markdown(msg["content"])
        if ui_role == "assistant":
            _render_sources(msg.get("sources", []))

# New query input
if query := st.chat_input("Ask about CMA, EDPB, OFCOM regulations …"):
    st.session_state.messages.append({"role": "human", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    sources_holder: list = []
    with st.chat_message("assistant"):
        try:
            full_response = st.write_stream(
                stream_response(st.session_state.session_id, query, sources_holder)
            )
        except Exception as exc:
            full_response = f"⚠️ Error: {exc}"
            st.error(full_response)
        _render_sources(sources_holder)

    st.session_state.messages.append(
        {"role": "ai", "content": full_response, "sources": sources_holder}
    )

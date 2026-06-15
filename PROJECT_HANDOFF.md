# Colt Compliance Chatbot — Project Handoff Document

> **Purpose:** Complete context for any developer (or Claude session) to pick up this project
> without needing prior conversation history.
> **Last updated:** 2026-06-07
> **Owner:** ashishkumar.s@prodapt.com

---

## 1. What This Project Is

A **RAG (Retrieval-Augmented Generation) chatbot** built for Colt Technology Services to
answer questions about regulatory documents — CMA (Competition and Markets Authority),
EDPB (European Data Protection Board), and OFCOM.

Key capabilities:
- Hybrid retrieval: BM25 sparse + dense vector search, fused via Reciprocal Rank Fusion
- Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- Streaming answers via SSE (token-by-token)
- Clickable URL citations (`📎 References`) sourced from scraped page metadata
- Persistent multi-session chat with editable names and per-session thread IDs
- Cross-session semantic memory recall

---

## 2. Repository Layout

```
colt-chatbot/
├── .gitignore
├── PROJECT_HANDOFF.md          ← this file
├── web_scrapper.py             ← async Playwright + httpx scraper
├── ofcom_scraped_data.txt      ← scraped OFCOM corpus (WEB SCRAPER OUTPUT format)
├── trial_data.txt              ← misc test data
│
└── RAG/                        ← main application root (always cd here to run)
    ├── .env                    ← secrets (not committed)
    ├── .env.example            ← template for .env
    ├── requirements.txt
    ├── ingest_cli.py           ← one-shot ingestion script
    ├── sessions.db             ← SQLite (auto-created at runtime)
    ├── chroma_db/              ← ChromaDB persistent store (auto-created)
    ├── CMA_scraped_data_cleaned.txt   ← CMA corpus (URL: ... format)
    ├── edbp_scraped_data_cleaned.txt  ← EDPB corpus (URL: ... format)
    │
    ├── backend/
    │   ├── main.py             ← FastAPI app + lifespan
    │   ├── config.py           ← Pydantic Settings (reads .env)
    │   ├── api/
    │   │   ├── routes.py       ← all API endpoints
    │   │   └── schemas.py      ← Pydantic request/response models
    │   ├── graph/
    │   │   └── rag_graph.py    ← LangGraph state machine (5-node DAG)
    │   ├── ingestion/
    │   │   └── document_loader.py  ← file parsing + chunking
    │   ├── memory/
    │   │   └── session_memory.py   ← SQLite CRUD + semantic memory
    │   └── vectorstore/
    │       └── chroma_store.py ← ChromaDB wrapper + BM25 + reranker
    │
    └── frontend/
        └── app.py              ← Streamlit UI
```

---

## 3. Tech Stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini (`gemini-2.5-flash`) via `langchain-google-genai` |
| Embeddings | `all-MiniLM-L6-v2` via `sentence-transformers` (384-dim, CPU) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers` |
| Sparse retrieval | BM25 via `rank-bm25` (in-memory, rebuilt from ChromaDB on first query) |
| Vector store | ChromaDB (Rust backend, local persist) via `langchain-chroma` |
| Orchestration | LangGraph (`StateGraph`) |
| Backend API | FastAPI + uvicorn (SSE streaming) |
| Frontend | Streamlit |
| Persistence | SQLite via SQLAlchemy (sessions + messages) |
| Scraper | Playwright (async Chromium) + httpx (file downloads) |

---

## 4. Python Environment

> **Critical:** Must use **Python 3.11 64-bit**. Python 3.14 32-bit has no pre-built
> ChromaDB wheel and triggers a Rust compilation that fails behind corporate SSL proxies.

```
Python: C:\Users\ashishkumar.s\AppData\Local\Programs\Python\Python311\python.exe
Venv:   C:\Users\ashishkumar.s\Desktop\COLT RAG CHATBOT\colt-chatbot\venv\
```

### Install dependencies (first time or after requirements change)

```powershell
cd "C:\Users\ashishkumar.s\Desktop\COLT RAG CHATBOT\colt-chatbot"
# Corporate SSL proxy — always use --trusted-host
.\venv\Scripts\pip install -r RAG\requirements.txt `
  --trusted-host pypi.org --trusted-host files.pythonhosted.org
```

### VS Code interpreter

`Ctrl+Shift+P` → **Python: Select Interpreter** → choose
`colt-chatbot\venv\Scripts\python.exe`
(IDE errors about unresolved imports are false positives if the venv is not selected.)

---

## 5. Configuration

All settings live in `RAG/.env` (never committed). `RAG/.env.example` is the template.

```ini
# Required
GOOGLE_API_KEY=<your-gemini-api-key>

# Optional overrides (these are the defaults)
LLM_MODEL=gemini-2.5-flash
LLM_TEMPERATURE=0.1
EMBEDDING_MODEL=all-MiniLM-L6-v2
RETRIEVAL_TOP_K=5
MEMORY_TOP_K=3
CHUNK_SIZE=700
CHUNK_OVERLAP=120
```

Full settings class — `RAG/backend/config.py`:

| Setting | Default | Notes |
|---|---|---|
| `google_api_key` | `""` | Required — from `.env` |
| `llm_model` | `gemini-2.5-flash` | |
| `llm_temperature` | `0.1` | |
| `embedding_model` | `all-MiniLM-L6-v2` | Max 256 tokens/chunk |
| `chroma_persist_dir` | `RAG/chroma_db/` | Auto-created |
| `docs_collection` | `documents` | Main knowledge base |
| `memory_collection` | `conversations` | Cross-session memory |
| `retrieval_top_k` | `5` | Final docs returned to LLM |
| `memory_top_k` | `3` | Past conversation excerpts |
| `use_reranker` | `True` | Set `False` to skip reranker |
| `reranker_model` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~85 MB, downloaded once |
| `hybrid_bm25_candidates` | `15` | BM25 pre-fetch pool |
| `hybrid_dense_candidates` | `15` | Dense pre-fetch pool |
| `chunk_size` | `800` | Characters per chunk |
| `chunk_overlap` | `100` | Overlap between chunks |
| `db_url` | `sqlite:///RAG/sessions.db` | |

---

## 6. How to Run

**Always run from `RAG/` directory** — the `backend` package is resolved relative to CWD.

```powershell
# Terminal 1 — Backend API
cd "C:\Users\ashishkumar.s\Desktop\COLT RAG CHATBOT\colt-chatbot\RAG"
..\venv\Scripts\uvicorn backend.main:app --reload
# Visit: http://localhost:8000/docs

# Terminal 2 — Frontend UI
cd "C:\Users\ashishkumar.s\Desktop\COLT RAG CHATBOT\colt-chatbot\RAG"
..\venv\Scripts\streamlit run frontend/app.py
# Visit: http://localhost:8501
```

---

## 7. Data Ingestion

### Auto-discovery (recommended)

Running `ingest_cli.py` with no arguments scans both `RAG/` and `colt-chatbot/` for
any file matching `*scraped*.txt` and ingests all of them:

```powershell
cd "C:\Users\ashishkumar.s\Desktop\COLT RAG CHATBOT\colt-chatbot\RAG"
..\venv\Scripts\python ingest_cli.py
```

Currently discovers and ingests:
1. `RAG/CMA_scraped_data_cleaned.txt` — ~30,256 pages → ~56,000 chunks
2. `RAG/edbp_scraped_data_cleaned.txt` — EDPB pages
3. `colt-chatbot/ofcom_scraped_data.txt` — OFCOM pages

### Explicit paths

```powershell
..\venv\Scripts\python ingest_cli.py path\to\file.txt path\to\another.txt
```

### Via the UI

Open the **Ingest Documents** expander in the sidebar → paste an absolute path → click Ingest.

### What ingestion does

1. Detects file format (scraper format vs plain text)
2. Parses each page block → extracts `url`, `title`, `page_content`
3. Chunks with `RecursiveCharacterTextSplitter` (chunk_size=800, overlap=100)
4. Embeds with `all-MiniLM-L6-v2` in batches of 5,000 (ChromaDB hard limit)
5. Upserts to ChromaDB `documents` collection
6. Invalidates BM25 cache (rebuilt lazily on next query)

> **Performance note:** 56k chunks ≈ 15–25 minutes on CPU.
> Once ingested, ChromaDB persists to disk; you do NOT need to re-ingest on restart.

---

## 8. Scraped Data File Formats

The ingestion pipeline handles three format variants automatically:

### Format A — New scraper (OFCOM)
File starts with `WEB SCRAPER OUTPUT` header line.
```
WEB SCRAPER OUTPUT

URL: https://www.ofcom.org.uk/some-page
TITLE: Page Title
------------------------------------------------------------
page content here...

============================================================

URL: https://www.ofcom.org.uk/another-page
...
```

### Format B — Cleaned/older scraper (EDPB, CMA)
File starts directly with `URL:`, no file header.
Uses either 40-dash or 60-dash separators between header and content.
```
URL: https://www.edpb.europa.eu/...
TITLE: Page Title
------------------------------------------------------------   ← 60 dashes (EDPB)
content here
============================================================

URL: https://www.gov.uk/...
TITLE: Page Title
----------------------------------------   ← 40 dashes (CMA)
content here
============================================================
```

**Detection logic** (`_is_scraper_format()`): reads the first non-empty line.
Returns `True` if it equals `"WEB SCRAPER OUTPUT"` or starts with `"URL: "`.

---

## 9. Web Scraper

File: `colt-chatbot/web_scrapper.py`

```python
# Current configuration (top of file)
START_URL          = "https://www.ofcom.org.uk/"
MAX_CRAWL_TASKS    = 5    # concurrent page crawlers
MAX_DOWNLOAD_TASKS = 3    # concurrent file downloaders
OUTPUT_FILE        = "ofcom_scraped_data.txt"
DOWNLOAD_DIR       = "downloaded_docs"
```

### Key features
- Async Playwright (headless Chromium) for JS-rendered pages
- `httpx.AsyncClient(verify=False)` for corporate SSL proxy bypass
- Downloads PDFs/DOCX/XLSX etc. to `downloaded_docs/` automatically
- Saves scraped text as **Format A** (with `WEB SCRAPER OUTPUT` header)
- Domain-restricted crawl (stays on `BASE_DOMAIN`)
- Deduplication via `visited` and `downloaded` sets

### To scrape a new site

```powershell
cd "C:\Users\ashishkumar.s\Desktop\COLT RAG CHATBOT\colt-chatbot"
# Edit START_URL and OUTPUT_FILE at the top of web_scrapper.py, then:
..\venv\Scripts\python web_scrapper.py
```

Then ingest the output:
```powershell
cd RAG
..\venv\Scripts\python ingest_cli.py ..\<output_file>.txt
```

---

## 10. Application Flow (End to End)

```
User types question in Streamlit
    │
    ▼
Streamlit POST /api/v1/chat/stream  (SSE)
    │
    ▼
FastAPI routes.py → get_graph().astream_events()
    │
    ▼
LangGraph RAG State Machine (5 nodes, sequential):

  1. load_history_node
     └─ SQLite: fetch last 10 messages for this session → chat_history

  2. retrieve_memory_node
     └─ ChromaDB `conversations` collection: cosine similarity search
        → top-3 past conversation excerpts → memories

  3. retrieve_context_node  ← HYBRID SEARCH
     ├─ Dense:  ChromaDB cosine similarity (top-15 candidates)
     ├─ Sparse: BM25Okapi in-memory index (top-15 candidates)
     ├─ Fuse:   Reciprocal Rank Fusion (RRF, k=60)
     └─ Rerank: CrossEncoder ms-marco-MiniLM-L-6-v2 (→ top-5 final)
     → context (page_content strings) + sources [{url, title}]

  4. generate_node
     └─ Build prompt with numbered source list
        System + chat_history + sources + context → Gemini gemini-2.5-flash
        → streaming tokens (ainvoke / astream_events)

  5. save_turn_node
     ├─ SQLite: save human + ai messages, update session.updated_at
     └─ ChromaDB `conversations`: index turn for future memory recall
    │
    ▼
SSE events emitted to Streamlit:
  {"type": "token",   "content": "..."} × N
  {"type": "sources", "content": [{url, title}, ...]}
  {"type": "done"}
    │
    ▼
Streamlit renders:
  - Tokens → streamed into chat bubble
  - Sources → 📎 References section with clickable links (target="_blank")
  - Thread ID → 🔖 Thread-XXXXXXXX badge in header and sidebar
```

---

## 11. API Endpoints

Base URL: `http://localhost:8000/api/v1`

| Method | Path | Description |
|---|---|---|
| `POST` | `/sessions` | Create new chat session |
| `GET` | `/sessions` | List all sessions (MRU order) |
| `PATCH` | `/sessions/{id}` | Rename a session |
| `GET` | `/sessions/{id}/messages` | Fetch message history |
| `POST` | `/chat/stream` | SSE streaming chat |
| `POST` | `/ingest` | Ingest documents from a path |
| `GET` | `/health` | Docs count + memory turns |
| `GET` | `/` | Redirects to `/docs` |

Interactive docs: `http://localhost:8000/docs`

---

## 12. Retrieval Architecture (Detail)

### Dense retrieval
- Model: `all-MiniLM-L6-v2` (384 dimensions, max 256 tokens)
- Distance: cosine similarity (normalized embeddings)
- Fetches `hybrid_dense_candidates = 15` documents

### BM25 sparse retrieval
- Library: `rank-bm25` (`BM25Okapi`)
- Index built lazily on first query from ChromaDB `collection.get()`
- Invalidated (and rebuilt next query) whenever `add_documents()` is called
- Tokenization: lowercase + strip punctuation + whitespace split
- Fetches `hybrid_bm25_candidates = 15` documents

### RRF fusion
- Formula: `score(doc) += 1 / (60 + rank)` for each result list
- Documents deduplicated by `hash(page_content[:300])`
- Merged list passed to reranker

### Cross-encoder reranking
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (~85 MB, downloaded once)
- Input: query × each candidate document (as pairs)
- Scores all `min(k*3, 15)` RRF candidates
- Returns top `retrieval_top_k = 5` by reranker score
- Disabled gracefully if model unavailable (`use_reranker: False` in config)

### Citations
- Each ChromaDB document chunk stores `metadata = {url, title, source}`
- `url` and `title` come from the scraped page's `URL:` and `TITLE:` header lines
- After retrieval, unique `{url, title}` pairs are collected in retrieval order
- Passed to LLM as a numbered list `[1] Title — URL`
- LLM instructed to cite by number e.g. `[1]`, `[2]`
- Frontend renders as clickable links that open in a new tab

---

## 13. Session / Memory Architecture

### SQLite (per-session conversation history)
- Table `sessions`: `id (UUID)`, `title`, `created_at`, `updated_at`
- Table `messages`: `id`, `session_id`, `role (human|ai)`, `content`, `created_at`
- `updated_at` bumped on every message → drives MRU session ordering

### ChromaDB `conversations` collection (cross-session semantic memory)
- After each turn, stores `"User: {query}\nAssistant: {response}"` as a document
- Metadata: `{session_id, timestamp}`
- On next turn, similarity-searched with the new query → top-3 past excerpts injected into prompt
- Allows the chatbot to remember relevant facts from previous sessions

### Thread IDs (UI only)
- Not stored separately — derived from the first 8 characters of the session UUID
- Format: `Thread-3F8B2A1C`
- Displayed: sidebar badge under each session, right-aligned in chat header

---

## 14. Bugs Fixed During Development

| # | Bug | Root cause | Fix |
|---|---|---|---|
| 1 | `ModuleNotFoundError: No module named 'langchain.schema'` | LangChain 0.2+ moved types to `langchain_core` | Updated all imports |
| 2 | ChromaDB `Batch size > 5461` error | Rust backend hard limit | Added 5,000-doc batch loop in `add_documents()` |
| 3 | `LangChainDeprecationWarning` for Chroma | `langchain_community.Chroma` deprecated | Switched to `langchain_chroma` |
| 4 | 404 on `GET /` | No root route defined | Added `RedirectResponse(url="/docs")` |
| 5 | `Source not found` on `ingest_cli.py` | Default path pointed to parent dir | Fixed `_RAG_DIR.parent` → `_RAG_DIR` |
| 6 | CMA file parsed 0 pages | Parser looked for 60-dash separator; CMA uses 40-dash | Replaced fixed string with regex `r"-{4,}"` |
| 7 | First page of OFCOM file silently dropped | `"WEB SCRAPER OUTPUT" in block` check skipped block 0 which contained first page | Strip header from raw text before splitting |
| 8 | EDPB data loaded with no URL metadata | `_is_scraper_format()` didn't recognise files starting with `URL:` directly | Added `or stripped.startswith("URL: ")` to detection |

---

## 15. Known Issues / Limitations

| Issue | Severity | Notes |
|---|---|---|
| `LangChainDeprecationWarning` for `HuggingFaceEmbeddings` | Low | Cosmetic; switch to `langchain_huggingface` package to fix |
| BM25 index held in RAM | Medium | For 100k+ chunks can use ~1–2 GB RAM; consider Elasticsearch for production |
| Reranker downloads ~85 MB on first run | Low | Cached after first run; fails silently if HuggingFace unreachable |
| Cross-session memory never pruned | Medium | `conversations` collection grows unbounded; add TTL or size cap |
| No auth on API | High (if exposed) | Fine for local dev; add OAuth/API key before any internet exposure |
| Corporate SSL proxy | Ongoing | `httpx.AsyncClient(verify=False)` in scraper; pip installs need `--trusted-host` |
| Streamlit sidebar edit form | Low | Inline rename requires two reruns; could be improved with `st.dialog` |
| `sessions.db` not in gitignore for RAG/ | Low | `*.db` pattern covers it but verify |

---

## 16. Potential Next Improvements

- [ ] **Better chunking**: semantic chunking (e.g. `langchain_experimental.text_splitter.SemanticChunker`) instead of character-based
- [ ] **Upgraded embeddings**: switch from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5` or `e5-base-v2` for better retrieval quality
- [ ] **Sparse index persistence**: serialize BM25 index to disk so it's not rebuilt on every server restart
- [ ] **Auto-title sessions**: after first message, ask Gemini to generate a 5-word session title
- [ ] **PDF ingestion**: scraped PDFs in `downloaded_docs/` are not yet ingested; `PyPDFLoader` is already in `LOADER_MAP`
- [ ] **Delete session**: add `DELETE /sessions/{id}` endpoint + UI button
- [ ] **Streaming citations**: emit partial sources mid-stream as they're retrieved, before generation starts
- [ ] **Hybrid dense upgrade**: switch to `langchain-huggingface` (drop `langchain-community` embeddings deprecation)
- [ ] **Docker-compose**: containerise backend + frontend for clean deployment

---

## 17. File-by-File Reference

### `RAG/backend/main.py`
FastAPI app with CORS middleware. Calls `init_db()` on startup (creates SQLite tables).
Root `/` redirects to `/docs`.

### `RAG/backend/config.py`
`pydantic_settings.BaseSettings` — reads from `.env` file automatically.
All tuneable parameters in one place.

### `RAG/backend/api/routes.py`
All REST endpoints. SSE `chat/stream` captures `on_chain_end` events from LangGraph
to extract `sources` (list of `{url, title}`) emitted after all tokens.

### `RAG/backend/api/schemas.py`
Pydantic models: `ChatRequest`, `SessionCreate`, `SessionResponse`, `SessionRename`,
`MessageResponse`, `IngestRequest`, `IngestResponse`, `HealthResponse`.

### `RAG/backend/graph/rag_graph.py`
LangGraph `StateGraph` with `RAGState` TypedDict.
Five nodes: `load_history → retrieve_memory → retrieve_context → generate → save_turn`.
`retrieve_context_node` calls `hybrid_search()` and extracts unique sources.
Prompt instructs Gemini to cite by number `[1]`, `[2]`.

### `RAG/backend/vectorstore/chroma_store.py`
`ChromaStore` wraps `langchain_chroma.Chroma`.
`BM25Index` class builds/queries BM25 index from ChromaDB collection.
`_reciprocal_rank_fusion()` merges ranked lists.
`_get_reranker()` loads `CrossEncoder` lazily with fallback.
`hybrid_search()` orchestrates: dense → BM25 → RRF → rerank → top-k.
Batch limit: 5,000 docs per `add_documents()` call.

### `RAG/backend/ingestion/document_loader.py`
`_is_scraper_format()`: detects scraper output by first non-empty line.
`_parse_scraped_txt()`: splits by `====` (60), finds dash-separator with regex `r"-{4,}"`,
extracts `URL:` and `TITLE:` into metadata.
`chunk_documents()`: `RecursiveCharacterTextSplitter`, chunk_size=800, overlap=100.
`ingest()`: load → chunk → `vectorstore.add_documents()`.

### `RAG/backend/memory/session_memory.py`
SQLAlchemy models: `ChatSession`, `ChatMessage`.
Key functions: `create_session`, `get_session`, `list_sessions` (MRU),
`update_session_title`, `save_message`, `get_messages`, `get_messages_as_dicts`,
`index_turn_in_memory`, `retrieve_relevant_memories`.

### `RAG/frontend/app.py`
Streamlit UI. Key functions:
- `_thread_id(session_id)` → `Thread-XXXXXXXX` (first 8 chars of UUID, uppercase)
- `stream_response()` → SSE consumer; yields tokens; populates `sources_out` list in-place
- `_render_sources()` → renders `📎 References` with `<a href target="_blank">` links
- Session list shows ▶ active marker + ✏️ edit button + thread badge
- Inline rename: text input + ✓ Save / ✗ Cancel columns

### `RAG/ingest_cli.py`
Auto-discovers `*scraped*.txt` files in `RAG/` and `colt-chatbot/`.
Validates all paths before loading the (slow) embedding model.
Logs chunk count per file and total vectors in store.

### `colt-chatbot/web_scrapper.py`
Async orchestrator: Playwright browser + httpx downloader.
`_extract_links()` → splits hrefs into (crawlable, downloadable) sets.
`_scrape_page()` → extracts `body.inner_text()`, writes Format A block to output file.
`_download_file()` → saves PDFs/DOCX etc. to `downloaded_docs/`.
`verify=False` on httpx client bypasses corporate SSL inspection.

---

## 18. Quick-Start Checklist

```
□ Python 3.11 64-bit installed at expected path
□ venv created and activated (or ..\venv\Scripts\... prefix used)
□ pip install -r RAG\requirements.txt (with --trusted-host flags if on corporate network)
□ RAG\.env created with GOOGLE_API_KEY set
□ cd into RAG\ before running uvicorn or streamlit
□ Run python ingest_cli.py to load all scraped data into ChromaDB (one-time, ~20 min)
□ Start uvicorn (Terminal 1) and streamlit (Terminal 2)
□ Open http://localhost:8501 → click ＋ New Chat → ask a question
```

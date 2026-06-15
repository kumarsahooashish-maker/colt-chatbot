import logging
import re
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)

from backend.config import settings

logger = logging.getLogger(__name__)

# Separator written by web_scrapper.py between pages (consistent across all scraped files)
_SCRAPER_BLOCK_SEP = "=" * 60

# Header-separator regex: any line that is 4 or more dashes (40-dash or 60-dash formats)
_HEADER_SEP_RE = re.compile(r"-{4,}")

LOADER_MAP = {
    ".pdf": PyPDFLoader,
}

try:
    from langchain_community.document_loaders import UnstructuredMarkdownLoader
    LOADER_MAP[".md"] = UnstructuredMarkdownLoader
except ImportError:
    pass


def _parse_scraped_txt(source: Path) -> List[Document]:
    """
    Parse the structured output produced by web_scrapper.py.

    Supports two variants:
      - Files with a "WEB SCRAPER OUTPUT" header line (ofcom_scraped_data.txt)
      - Files starting directly with "URL: ..." (edbp_scraped_data_cleaned.txt)

    Each page block has the form:
        URL: https://...
        TITLE: ...
        ------------------------------------------------------------ (60 dashes)
        <page content>
        ============================================================ (60 equals, block separator)

    Returns one Document per page with 'url', 'title', and 'source' metadata
    so every chunk produced by the splitter inherits those citation fields.
    """
    text = source.read_text(encoding="utf-8")

    # Strip the optional "WEB SCRAPER OUTPUT" file-level header BEFORE splitting
    # so that the first URL block is NOT included in the skipped header block.
    stripped = text.lstrip()
    if stripped.startswith("WEB SCRAPER OUTPUT"):
        text = stripped[len("WEB SCRAPER OUTPUT"):].lstrip()

    blocks = text.split(_SCRAPER_BLOCK_SEP)
    docs: List[Document] = []

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Locate the dash-separator line (handles 40-dash CMA format and 60-dash EDPB/OFCOM format)
        sep_match = _HEADER_SEP_RE.search(block)
        if not sep_match:
            continue

        header_section = block[: sep_match.start()]
        content = block[sep_match.end() :].strip()

        if not content:
            continue

        url, title = "", ""
        for line in header_section.splitlines():
            if line.startswith("URL: "):
                url = line[5:].strip()
            elif line.startswith("TITLE: "):
                title = line[7:].strip()

        docs.append(Document(
            page_content=content,
            metadata={"url": url, "title": title, "source": str(source)},
        ))

    logger.info(
        "Parsed %d pages from scraper-format file: %s", len(docs), source.name
    )
    return docs


def _is_scraper_format(source: Path) -> bool:
    """
    Detect web_scrapper.py output by inspecting the first two non-empty lines.
    Handles both:
      - Files with a "WEB SCRAPER OUTPUT" header (new scraper format)
      - Files that start directly with "URL: ..." (cleaned/older format)
    """
    try:
        with source.open(encoding="utf-8") as f:
            for _ in range(5):          # look at first 5 non-empty lines
                line = f.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                return stripped == "WEB SCRAPER OUTPUT" or stripped.startswith("URL: ")
    except Exception:
        pass
    return False


def load_documents(source_path: str | Path) -> List[Document]:
    source = Path(source_path)
    docs: List[Document] = []

    if source.is_file():
        if source.suffix.lower() == ".txt":
            if _is_scraper_format(source):
                docs = _parse_scraped_txt(source)
            else:
                loader = TextLoader(str(source), encoding="utf-8")
                docs = loader.load()
                logger.info("Loaded plain text file: %s", source.name)
        else:
            loader_cls = LOADER_MAP.get(source.suffix.lower())
            if not loader_cls:
                raise ValueError(f"Unsupported file type: {source.suffix}")
            loader = loader_cls(str(source))
            docs = loader.load()
            logger.info("Loaded %d page(s) from %s", len(docs), source.name)

    elif source.is_dir():
        # Plain text files in directories — use TextLoader (not scraper format)
        txt_loader = DirectoryLoader(
            str(source),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            silent_errors=True,
        )
        loaded = txt_loader.load()
        docs.extend(loaded)
        if loaded:
            logger.info("Loaded %d .txt file(s) from directory", len(loaded))

        for suffix, loader_cls in LOADER_MAP.items():
            dir_loader = DirectoryLoader(
                str(source),
                glob=f"**/*{suffix}",
                loader_cls=loader_cls,
                silent_errors=True,
            )
            loaded = dir_loader.load()
            docs.extend(loaded)
            if loaded:
                logger.info("Loaded %d %s file(s) from directory", len(loaded), suffix)
    else:
        raise FileNotFoundError(f"Path not found: {source}")

    if not docs:
        raise ValueError(f"No documents found at: {source}")

    return docs


def chunk_documents(docs: List[Document], strategy: str | None = None) -> List[Document]:
    strategy = strategy or settings.chunk_strategy
    chunks = _semantic_chunk(docs) if strategy == "semantic" else _recursive_chunk(docs)
    logger.info("Split %d doc(s) into %d chunks (strategy=%s)", len(docs), len(chunks), strategy)
    return chunks


def _recursive_chunk(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def _semantic_chunk(docs: List[Document]) -> List[Document]:
    # Imported lazily so recursive-mode ingestion never pays for these.
    from langchain_experimental.text_splitter import SemanticChunker
    from backend.embeddings import build_embeddings

    chunker = SemanticChunker(
        build_embeddings(),
        breakpoint_threshold_type=settings.semantic_breakpoint_type,
        breakpoint_threshold_amount=settings.semantic_breakpoint_amount,
    )
    # Safety cap: SemanticChunker can emit oversized chunks; hard-split any
    # that exceed the embedding model's token window.
    guard = RecursiveCharacterTextSplitter(
        chunk_size=settings.semantic_max_chars,
        chunk_overlap=settings.chunk_overlap,
    )
    out: List[Document] = []
    for c in chunker.split_documents(docs):
        if len(c.page_content) > settings.semantic_max_chars:
            out.extend(guard.split_documents([c]))
        else:
            out.append(c)
    return out


def ingest(source_path: str | Path, vectorstore) -> int:
    docs = load_documents(source_path)
    chunks = chunk_documents(docs)
    vectorstore.add_documents(chunks)
    logger.info("Ingested %d chunks from %s", len(chunks), source_path)
    return len(chunks)
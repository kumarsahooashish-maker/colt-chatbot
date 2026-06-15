"""
Standalone ingestion script — run this once to load documents into ChromaDB.

Usage:
    python ingest_cli.py                           # auto-discovers all scraped data files
    python ingest_cli.py path/to/file_or_folder    # ingests the given path
    python ingest_cli.py file1.txt file2.txt       # ingests multiple explicit sources
"""

import sys
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

_RAG_DIR = Path(__file__).parent

# Directories to scan when no explicit sources are given
_SEARCH_DIRS = [_RAG_DIR, _RAG_DIR.parent]

# Pattern for auto-discovery (matches *_scraped_data*.txt and *_scraped*.txt)
_SCRAPED_GLOB = "*scraped*.txt"


def _discover_sources() -> list[Path]:
    """
    Find all scraped-data text files in the RAG directory and its parent.
    Returns them sorted so ingestion order is deterministic.
    """
    found: dict[Path, None] = {}  # use dict to preserve insertion order + deduplicate
    for search_dir in _SEARCH_DIRS:
        for p in sorted(search_dir.glob(_SCRAPED_GLOB)):
            found[p.resolve()] = None
    return list(found.keys())


def main():
    if len(sys.argv) > 1:
        sources = [Path(p) for p in sys.argv[1:]]
    else:
        sources = _discover_sources()
        if sources:
            logger.info("Auto-discovered %d scraped data file(s):", len(sources))
            for s in sources:
                logger.info("  %s", s)
        else:
            logger.error(
                "No scraped data files found in %s or %s. "
                "Pass an explicit path, e.g.:  python ingest_cli.py path/to/file.txt",
                _RAG_DIR, _RAG_DIR.parent,
            )
            sys.exit(1)

    # Validate all paths before starting the (slow) embedding model load
    for source in sources:
        if not source.exists():
            logger.error("Source not found: %s", source)
            sys.exit(1)

    logger.info("Loading config and embedding model …")
    from backend.vectorstore.chroma_store import get_doc_store
    from backend.ingestion.document_loader import ingest

    doc_store = get_doc_store()
    total_chunks = 0

    for source in sources:
        logger.info("Starting ingestion from: %s", source)
        n = ingest(source, doc_store)
        logger.info("  → %d chunks ingested from %s", n, source.name)
        total_chunks += n

    logger.info("Done — %d total chunks in ChromaDB (collection: 'documents')", total_chunks)
    logger.info("Total vectors in store: %d", doc_store.count())


if __name__ == "__main__":
    main()

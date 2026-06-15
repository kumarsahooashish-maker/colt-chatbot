import asyncio
import re
import time
import warnings
from pathlib import Path
from urllib.parse import urljoin, urlparse

import aiofiles
import httpx
from playwright.async_api import async_playwright

# --- CONFIGURATION ---
START_URL         = "https://www.ofcom.org.uk/"
MAX_CRAWL_TASKS   = 5   # concurrent page crawlers
MAX_DOWNLOAD_TASKS = 3  # concurrent file downloaders
OUTPUT_FILE       = "ofcom_scraped_data.txt"
DOWNLOAD_DIR      = "downloaded_docs"
# ---------------------

BASE_DOMAIN = urlparse(START_URL).netloc

# Extensions to download and store locally
_DOWNLOAD_EXTENSIONS = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt"}

# Extensions to ignore entirely (binary/media, not useful for RAG)
_IGNORE_EXTENSIONS = {
    ".zip", ".tar", ".gz", ".png", ".jpg", ".jpeg", ".gif",
    ".svg", ".mp4", ".mp3", ".wav", ".csv", ".xml", ".json",
}

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


def _url_extension(url: str) -> str:
    return Path(urlparse(url).path.lower()).suffix


def _is_crawlable(url: str) -> bool:
    ext = _url_extension(url)
    return ext not in _DOWNLOAD_EXTENSIONS and ext not in _IGNORE_EXTENSIONS


def _is_downloadable(url: str) -> bool:
    return _url_extension(url) in _DOWNLOAD_EXTENSIONS


def _safe_filename(url: str) -> str:
    name = urlparse(url).path.split("/")[-1].split("?")[0]
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    return name or "download"


def _clean_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


# ---------------------------------------------------------------------------
# Link extraction — returns (crawlable, downloadable) as separate sets
# ---------------------------------------------------------------------------

async def _extract_links(page, current_url: str) -> tuple[set[str], set[str]]:
    crawlable: set[str] = set()
    downloadable: set[str] = set()
    try:
        hrefs = await page.locator("a[href]").evaluate_all(
            "elements => elements.map(el => el.getAttribute('href'))"
        )
        for href in hrefs:
            if not href or href.startswith(("mailto:", "tel:", "javascript:")):
                continue
            full_url = urljoin(current_url, href).split("#")[0].rstrip("/")
            parsed = urlparse(full_url)
            if parsed.scheme not in ("http", "https"):
                continue

            if _is_downloadable(full_url):
                # Allow documents from any domain (CDN-hosted PDFs are common)
                downloadable.add(full_url)
            elif parsed.netloc == BASE_DOMAIN and _is_crawlable(full_url):
                crawlable.add(full_url)

    except Exception as exc:
        print(f"  [link error] {current_url}: {exc}")

    return crawlable, downloadable


# ---------------------------------------------------------------------------
# File downloader
# ---------------------------------------------------------------------------

async def _download_file(
    url: str,
    dl_semaphore: asyncio.Semaphore,
    client: httpx.AsyncClient,
) -> None:
    async with dl_semaphore:
        filename = _safe_filename(url)
        dest = Path(DOWNLOAD_DIR) / filename

        if dest.exists():
            print(f"  [skip] already exists: {filename}")
            return

        try:
            print(f"  Downloading: {filename}")
            response = await client.get(url, follow_redirects=True, timeout=60.0)
            response.raise_for_status()

            async with aiofiles.open(dest, "wb") as f:
                await f.write(response.content)

            size_kb = len(response.content) / 1024
            print(f"  Saved file ({size_kb:,.1f} KB): {filename}")

        except Exception as exc:
            print(f"  [download error] {filename}: {exc}")


# ---------------------------------------------------------------------------
# Page scraper
# ---------------------------------------------------------------------------

async def _scrape_page(
    browser,
    url: str,
    crawl_semaphore: asyncio.Semaphore,
    dl_semaphore: asyncio.Semaphore,
    visited: set[str],
    downloaded: set[str],
    queue: asyncio.Queue,
    lock: asyncio.Lock,
    active_tasks: list,
    client: httpx.AsyncClient,
) -> None:
    async with crawl_semaphore:
        print(f"Crawling: {url}")
        context = await browser.new_context(user_agent=_USER_AGENT)
        page = await context.new_page()
        try:
            response = await page.goto(url, wait_until="domcontentloaded", timeout=30000)

            content_type = response.headers.get("content-type", "") if response else ""
            if content_type and "text/html" not in content_type:
                print(f"  [skip] non-HTML ({content_type.split(';')[0]}): {url}")
                return

            title = await page.title()
            body_text = await page.locator("body").inner_text()
            content = _clean_text(body_text)

            async with aiofiles.open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                await f.write(f"URL: {url}\n")
                await f.write(f"TITLE: {title}\n")
                await f.write("-" * 60 + "\n")
                await f.write(content)
                await f.write("\n\n" + "=" * 60 + "\n\n")

            print(f"  Saved ({len(content):,} chars): {title[:70]}")

            crawlable, downloadable = await _extract_links(page, url)

            async with lock:
                # Queue new pages for crawling
                for link in crawlable:
                    if link not in visited:
                        visited.add(link)
                        await queue.put(link)

                # Spawn a download task for each new file found
                for link in downloadable:
                    if link not in downloaded:
                        downloaded.add(link)
                        task = asyncio.create_task(
                            _download_file(link, dl_semaphore, client)
                        )
                        active_tasks.append(task)

        except Exception as exc:
            print(f"  [error] {url}: {exc}")
        finally:
            await context.close()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

async def _master_crawler() -> None:
    Path(DOWNLOAD_DIR).mkdir(exist_ok=True)

    visited: set[str] = {START_URL}
    downloaded: set[str] = set()
    queue: asyncio.Queue = asyncio.Queue()
    lock = asyncio.Lock()
    crawl_semaphore = asyncio.Semaphore(MAX_CRAWL_TASKS)
    dl_semaphore = asyncio.Semaphore(MAX_DOWNLOAD_TASKS)

    await queue.put(START_URL)

    # verify=False handles corporate SSL inspection proxies
    warnings.filterwarnings("ignore", message="Unverified HTTPS request")
    async with httpx.AsyncClient(
        headers={"User-Agent": _USER_AGENT},
        verify=False,
    ) as client:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            active_tasks: list[asyncio.Task] = []

            while not queue.empty() or active_tasks:
                active_tasks = [t for t in active_tasks if not t.done()]

                while len(active_tasks) < MAX_CRAWL_TASKS and not queue.empty():
                    url = await queue.get()
                    task = asyncio.create_task(
                        _scrape_page(
                            browser, url,
                            crawl_semaphore, dl_semaphore,
                            visited, downloaded,
                            queue, lock, active_tasks,
                            client,
                        )
                    )
                    active_tasks.append(task)

                await asyncio.sleep(0.05)

            await browser.close()

    print(f"\nFinished.")
    print(f"  Pages scraped   : {len(visited)}")
    print(f"  Files downloaded: {len(downloaded)}  →  ./{DOWNLOAD_DIR}/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("WEB SCRAPER OUTPUT\n\n")

    start = time.perf_counter()
    asyncio.run(_master_crawler())
    elapsed = time.perf_counter() - start
    print(f"Total time: {int(elapsed // 60)}m {elapsed % 60:.2f}s")

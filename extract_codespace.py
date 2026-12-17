#!/usr/bin/env python3
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlsplit

import fitz
from playwright.async_api import async_playwright

BASE_URL = "https://sync.divinetruth.com/dt/docts/"
OUTPUT_FILE = Path("divinetruth_corpus.jsonl")
CONCURRENCY = 4
REQUEST_TIMEOUT = 120_000
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
BLOCKED_RESOURCE_TYPES = {"image", "stylesheet", "font", "media"}
YEAR_RE = re.compile(r"^(19|20)\d{2}/?$")
DATE_RE = re.compile(r"(?P<year>(?:19|20)\d{2})(?P<month>\d{2})(?P<day>\d{2})")
DOC_TYPE_RE = re.compile(r"--\s*([A-Za-z][A-Za-z0-9 _-]*?)\s*(?=\.pdf$)", re.IGNORECASE)


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_filename_metadata(url: str) -> dict[str, Any]:
    filename = unquote(Path(urlsplit(url).path).name)
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename

    date_match = DATE_RE.search(stem)
    year = date_match.group("year") if date_match else None
    date = None
    if date_match:
        year_i, month_i, day_i = (
            int(date_match.group("year")),
            int(date_match.group("month")),
            int(date_match.group("day")),
        )
        if 1 <= month_i <= 12 and 1 <= day_i <= 31:
            date = f"{year_i:04d}-{month_i:02d}-{day_i:02d}"
            # Best-effort sanity check; keep raw components if invalid calendar date.
            try:
                import datetime as _dt

                _dt.date(year_i, month_i, day_i)
            except ValueError:
                date = None

    doc_type_match = DOC_TYPE_RE.search(filename)
    doc_type = doc_type_match.group(1).strip().replace("_", " ") if doc_type_match else None

    # Title: remove date prefix and trailing doc-type marker when present.
    title = stem
    if date_match:
        # Drop leading date and common separators.
        title = re.sub(r"^(?:19|20)\d{2}\d{2}\d{2}[\s_-]*", "", title)
    # Remove trailing " -- Type" or " - Type" style markers.
    title = re.sub(r"\s*--\s*[A-Za-z][A-Za-z0-9 _-]*\s*$", "", title)
    title = re.sub(r"[_]+", " ", title).strip(" -_")
    if not title:
        title = stem

    # Fallback year from URL path if filename has no date.
    if not year:
        parts = [p for p in urlsplit(url).path.split("/") if p]
        for part in parts:
            if re.fullmatch(r"(?:19|20)\d{2}", part):
                year = part
                break

    return {
        "filename": filename,
        "year": year,
        "date": date,
        "title": title,
        "doc_type": doc_type,
    }


def extract_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": i, "text": text})
    return pages


async def load_completed_urls(path: Path) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                log(f"[resume] Skipping malformed JSONL line {line_no}")
                continue
            url = obj.get("url")
            if isinstance(url, str) and url:
                completed.add(url)
    return completed


def is_within_base(url: str) -> bool:
    base = urlsplit(BASE_URL)
    u = urlsplit(url)
    if u.scheme not in ("http", "https"):
        return False
    if u.netloc != base.netloc:
        return False
    base_path = base.path.rstrip("/") + "/"
    return u.path.startswith(base_path)


def normalize_url(url: str) -> str:
    # Drop fragments and query strings (directory listings use sort query params).
    parts = urlsplit(url)
    path = parts.path
    # Collapse duplicate slashes except scheme.
    path = re.sub(r"/{2,}", "/", path)
    return parts._replace(path=path, query="", fragment="").geturl()


async def collect_pdf_urls(context) -> list[str]:
    """Recursively crawl the docts archive and collect unique PDF URLs."""
    visited_pages: set[str] = set()
    pdf_urls: set[str] = set()
    queue: list[str] = [BASE_URL]

    # Ensure explicit year folders are queued (2005-2023) in case not linked.
    for year in range(2005, 2024):
        queue.append(urljoin(BASE_URL, f"{year}/"))

    page = await context.new_page()

    async def handle_route(route):
        if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
            await route.abort()
        else:
            await route.continue_()

    await page.route("**/*", handle_route)

    while queue:
        current = normalize_url(queue.pop(0))
        if current in visited_pages:
            continue
        if not is_within_base(current):
            continue
        # Only crawl directory-like pages within docts.
        if not current.endswith("/"):
            # Could still be a directory index without trailing slash; allow first fetch.
            pass
        visited_pages.add(current)

        try:
            resp = await page.goto(current, wait_until="domcontentloaded", timeout=REQUEST_TIMEOUT)
        except Exception as e:
            log(f"[crawl] Error loading {current}: {e}")
            continue

        if resp is None or not resp.ok:
            status = resp.status if resp else "no response"
            # 404s for missing year folders are expected; log quietly.
            if status == 404:
                log(f"[crawl] Not found (skipping): {current}")
            else:
                log(f"[crawl] HTTP {status} for {current}")
            continue

        content_type = (resp.headers or {}).get("content-type", "").lower()
        if "text/html" not in content_type and "application/xhtml" not in content_type:
            continue

        try:
            hrefs = await page.eval_on_selector_all(
                "a[href]",
                "els => els.map(e => e.getAttribute('href'))",
            )
        except Exception as e:
            log(f"[crawl] Failed to read links on {current}: {e}")
            continue

        for href in hrefs:
            if not href:
                continue
            href = href.strip()
            if not href or href.startswith("#"):
                continue
            if href.lower().startswith(("javascript:", "mailto:", "tel:")):
                continue
            abs_url = normalize_url(urljoin(current, href))
            if not is_within_base(abs_url):
                continue

            path_lower = urlsplit(abs_url).path.lower()
            if path_lower.endswith(".pdf"):
                pdf_urls.add(abs_url)
                continue

            # Follow subdirectories under docts (including year folders and any nested dirs).
            # Heuristic: treat links ending with '/' or with no extension as crawl targets.
            path = urlsplit(abs_url).path
            last_seg = path.rsplit("/", 1)[-1]
            has_ext = "." in last_seg
            if path.endswith("/") or not has_ext:
                if abs_url not in visited_pages:
                    queue.append(abs_url)

        log(f"[crawl] Visited {len(visited_pages)} pages, found {len(pdf_urls)} PDFs so far...")

    await page.close()

    # Return stable, sorted list for reproducible progress.
    return sorted(pdf_urls)


async def fetch_and_extract(
    idx: int,
    total: int,
    url: str,
    context,
    sem: asyncio.Semaphore,
    write_lock: asyncio.Lock,
    out_f,
) -> bool:
    async with sem:
        try:
            resp = await context.request.get(url, timeout=REQUEST_TIMEOUT)
            if not resp.ok:
                log(f"[{idx}/{total}] HTTP {resp.status}: {url}")
                return False
            pdf_bytes = await resp.body()
        except Exception as e:
            log(f"[{idx}/{total}] Download error for {url}: {e}")
            return False

    # Parse/extract outside the network semaphore to avoid holding it during CPU work.
    try:
        meta = parse_filename_metadata(url)
        pages = await asyncio.to_thread(extract_pages, pdf_bytes)
        record = {
            "url": url,
            "filename": meta["filename"],
            "year": meta["year"],
            "date": meta["date"],
            "title": meta["title"],
            "doc_type": meta["doc_type"],
            "page_count": len(pages),
            "pages": pages,
        }
        line = json.dumps(record, ensure_ascii=False)
    except Exception as e:
        log(f"[{idx}/{total}] Parse/extract error for {url}: {e}")
        return False

    try:
        async with write_lock:
            out_f.write(line + "\n")
            out_f.flush()
            os.fsync(out_f.fileno())
    except Exception as e:
        log(f"[{idx}/{total}] Write error for {url}: {e}")
        return False

    log(f"[{idx}/{total}] Extracted ({len(pages)} pages): {meta['filename']}")
    return True


async def main() -> None:
    completed = await load_completed_urls(OUTPUT_FILE)
    if completed:
        log(f"[resume] Found {len(completed)} already-extracted documents in {OUTPUT_FILE}")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=USER_AGENT,
            accept_downloads=False,
        )

        # Block non-essential resources for all pages in this context.
        async def route_handler(route):
            rt = route.request.resource_type
            url = route.request.url.lower()
            if rt in BLOCKED_RESOURCE_TYPES:
                await route.abort()
                return
            # Also block common static assets by extension.
            if re.search(r"\.(?:png|jpg|jpeg|gif|css|woff2?|svg|ico)(?:\?|$)", url):
                await route.abort()
                return
            await route.continue_()

        await context.route("**/*", route_handler)

        try:
            log(f"[crawl] Starting crawl at {BASE_URL}")
            pdf_urls = await collect_pdf_urls(context)
            log(f"[crawl] Discovered {len(pdf_urls)} unique PDF URLs total")

            pending = [u for u in pdf_urls if u not in completed]
            skipped = len(pdf_urls) - len(pending)
            if skipped:
                log(f"[resume] Skipping {skipped} already-extracted PDFs")
            log(f"[extract] {len(pending)} PDFs to extract (concurrency={CONCURRENCY})")

            if not pending:
                log("[done] Nothing to do. Corpus is up to date.")
                return

            sem = asyncio.Semaphore(CONCURRENCY)
            write_lock = asyncio.Lock()
            total = len(pending)
            success = 0
            failed = 0

            # Open in append mode so we never clobber existing data.
            with OUTPUT_FILE.open("a", encoding="utf-8") as out_f:
                tasks = []
                for i, url in enumerate(pending, start=1):
                    tasks.append(
                        asyncio.create_task(
                            fetch_and_extract(i, total, url, context, sem, write_lock, out_f)
                        )
                    )

                # Consume as they complete to keep memory bounded and show progress naturally.
                for coro in asyncio.as_completed(tasks):
                    ok = await coro
                    if ok:
                        success += 1
                    else:
                        failed += 1

            log(
                f"[done] Extraction finished. Success: {success}, Failed: {failed}, "
                f"Output: {OUTPUT_FILE}"
            )
        finally:
            await context.close()
            await browser.close()


if __name__ == "__main__":
    asyncio.run(main())

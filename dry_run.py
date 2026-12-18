import asyncio
from urllib.parse import urljoin, unquote
from playwright.async_api import async_playwright

BASE_URL = "https://sync.divinetruth.com/dt/docts/"

visited_dirs = set()
pdf_urls = set()

async def crawl_directory(page, url: str):
    if url in visited_dirs:
        return
    visited_dirs.add(url)

    try:
        # Wait for networkidle so the JS security check clears and renders the folder
        await page.goto(url, wait_until="networkidle", timeout=30000)
        # Small extra pause in case of a delayed JS redirect
        await asyncio.sleep(1.5)
        hrefs = await page.eval_on_selector_all("a", "els => els.map(e => e.getAttribute('href'))")
    except Exception as e:
        print(f"[ERROR] Could not read folder {url}: {e}")
        return

    subfolders = []
    for href in hrefs:
        if not href or href.startswith("?") or href == "../":
            continue

        full_url = urljoin(url, href)
        # Stay strictly inside /dt/docts/ and ignore parent links
        if not full_url.startswith(BASE_URL) or full_url == url:
            continue

        if full_url.endswith("/"):
            subfolders.append(full_url)
        elif full_url.lower().endswith(".pdf"):
            pdf_urls.add(full_url)

    print(f"[SCAN] {unquote(url.replace(BASE_URL, '/'))} -> Found {len(subfolders)} folders | Total PDFs queued: {len(pdf_urls)}")

    for sub in subfolders:
        await asyncio.sleep(0.8)  # Keeps CPU load and server requests gentle
        await crawl_directory(page, sub)

async def check_pdf_size(context, url: str) -> int:
    try:
        resp = await context.request.head(url, timeout=15000)
        return int(resp.headers.get("content-length", 0))
    except Exception:
        return 0

async def main():
    async with async_playwright() as p:
        # Use low-memory flags suitable for an 8GB RAM system
        browser = await p.chromium.launch(
            headless=True,
            args=["--disable-gpu", "--disable-dev-shm-usage", "--no-sandbox"]
        )
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        await context.route("**/*.{png,jpg,jpeg,gif,css,woff,woff2}", lambda r: r.abort())

        page = await context.new_page()
        print(f"Starting safe local dry-run scan on {BASE_URL}...\n")
        await crawl_directory(page, BASE_URL)

        print(f"\nDirectory crawl complete. Found {len(pdf_urls)} unique PDFs.")
        print("Checking file sizes via HTTP HEAD requests (no PDFs downloaded)...\n")

        pdf_list = list(pdf_urls)
        sizes = []
        # Small batches of 5 to keep CPU and network steady
        for i in range(0, len(pdf_list), 5):
            batch = pdf_list[i:i+5]
            batch_sizes = await asyncio.gather(*(check_pdf_size(context, u) for u in batch))
            sizes.extend(batch_sizes)
            await asyncio.sleep(0.3)

        total_bytes = sum(sizes)
        unknown_sizes = sizes.count(0)
        total_mb = total_bytes / (1024 * 1024)
        total_gb = total_mb / 1024

        print("=" * 45)
        print("DRY-RUN SUMMARY")
        print("=" * 45)
        print(f"Total Folders Scanned : {len(visited_dirs)}")
        print(f"Total PDFs Found      : {len(pdf_urls)}")
        print(f"Known Total Size      : {total_mb:,.2f} MB ({total_gb:,.2f} GB)")
        if unknown_sizes:
            print(f"Unknown Size Count    : {unknown_sizes} files")
        print("=" * 45)

        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())

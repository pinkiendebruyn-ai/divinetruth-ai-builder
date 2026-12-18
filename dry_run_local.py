import asyncio
from urllib.parse import unquote
from playwright.async_api import async_playwright

BASE_URL = "https://" + "sync." + "divinetruth.com" + "/dt/docts/"

visited_dirs = set()
pdf_urls = set()

async def crawl_directory(page, url: str):
    if url in visited_dirs:
        return
    visited_dirs.add(url)

    try:
        await page.goto(url, wait_until="networkidle", timeout=30000)
        await asyncio.sleep(2.0)
        hrefs = await page.eval_on_selector_all("a", "els => els.map(e => e.href)")
    except Exception as e:
        print(f"[ERROR] Could not read folder {url}: {e}")
        return

    subfolders = []
    for full_url in hrefs:
        clean_url = full_url.split("?")[0].split("#")[0]
        if not clean_url.startswith(BASE_URL) or len(clean_url) <= len(url):
            continue

        if clean_url.endswith("/"):
            subfolders.append(clean_url)
        elif clean_url.lower().endswith(".pdf"):
            pdf_urls.add(clean_url)

    rel_path = unquote(url.replace(BASE_URL, "/"))
    print(f"[SCAN] {rel_path} -> Found {len(subfolders)} folders | Total PDFs queued: {len(pdf_urls)}")

    if url == BASE_URL and not subfolders and not pdf_urls:
        body_text = await page.inner_text("body")
        print("\n[DEBUG] Page text rendered:\n", body_text[:500])

    for sub in subfolders:
        await asyncio.sleep(0.8)
        await crawl_directory(page, sub)

async def check_pdf_size(context, url: str) -> int:
    try:
        resp = await context.request.head(url, timeout=15000)
        return int(resp.headers.get("content-length", 0))
    except Exception:
        return 0

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            channel="msedge",
            headless=True,
            args=["--disable-gpu", "--no-sandbox"]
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

#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterator

import chromadb
from fastembed import TextEmbedding

CORPUS_FILE = Path("divinetruth_corpus.jsonl")
PART_FILES = [Path("divinetruth_corpus_part1.jsonl"), Path("divinetruth_corpus_part2.jsonl")]
DB_DIR = Path("chroma_db")
COLLECTION_NAME = "divinetruth_corpus"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
BATCH_SIZE = 128
SEEN_URLS_FILE = DB_DIR / "indexed_urls.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def iter_corpus_records() -> Iterator[dict[str, Any]]:
    sources: list[Path] = []
    if CORPUS_FILE.exists() and CORPUS_FILE.stat().st_size > 0:
        sources = [CORPUS_FILE]
    else:
        sources = [p for p in PART_FILES if p.exists() and p.stat().st_size > 0]
        if sources:
            log(f"[index] {CORPUS_FILE} missing/empty; using split parts: {', '.join(p.name for p in sources)}")
    if not sources:
        raise FileNotFoundError(
            "No corpus file found. Expected divinetruth_corpus.jsonl or part1/part2 JSONL files."
        )

    for path in sources:
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    log(f"[index] Skipping malformed JSON in {path.name}:{line_no}: {e}")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


def sanitize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


def make_chunk_id(url: str, page: int, chunk_index: int) -> str:
    key = f"{url}|{page}|{chunk_index}".encode("utf-8", errors="ignore")
    return hashlib.sha1(key).hexdigest()


def load_seen_urls_cache() -> set[str]:
    if not SEEN_URLS_FILE.exists():
        return set()
    try:
        data = json.loads(SEEN_URLS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(u).strip() for u in data if isinstance(u, str) and str(u).strip()}
    except Exception as e:
        log(f"[index] Warning: could not read {SEEN_URLS_FILE}: {e}")
    return set()


def save_seen_urls_cache(urls: set[str]) -> None:
    try:
        SEEN_URLS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = SEEN_URLS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(sorted(urls), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(SEEN_URLS_FILE)
    except Exception as e:
        log(f"[index] Warning: could not write {SEEN_URLS_FILE}: {e}")


def get_existing_indexed_urls(collection: Any) -> tuple[set[str], bool]:
    """
    Collect unique document URLs already indexed in the collection.
    Returns (urls, complete_scan).
    """
    cached = load_seen_urls_cache()
    urls: set[str] = set(cached)
    offset = 0
    batch_size = 5000
    scanned_any = False
    while True:
        try:
            result = collection.get(include=["metadatas"], limit=batch_size, offset=offset)
        except Exception as e:
            # Chroma can error when scanning very large collections; fall back to cache.
            log(f"[index] Warning: metadata scan stopped at offset {offset}: {e}")
            if urls:
                log(f"[index] Using {len(urls)} URL(s) from indexed URL cache/partial scan.")
                return urls, False
            return set(), False
        metadatas = result.get("metadatas") or []
        if not metadatas:
            break
        scanned_any = True
        for meta in metadatas:
            if not isinstance(meta, dict):
                continue
            url = meta.get("url")
            if isinstance(url, str) and url.strip():
                urls.add(url.strip())
        got = len(metadatas)
        offset += got
        if got < batch_size:
            break
    # Persist cache when we scanned successfully (or confirmed empty).
    if scanned_any or not cached:
        save_seen_urls_cache(urls)
    return urls, True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or incrementally update the Divine Truth Chroma index.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild the collection from scratch.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_count = collection.count()
    existing_urls: set[str] = set()
    rebuild = bool(getattr(args, "rebuild", False))

    if rebuild and existing_count > 0:
        log(f"[index] --rebuild requested. Deleting existing collection '{COLLECTION_NAME}' ({existing_count} chunks).")
        client.delete_collection(COLLECTION_NAME)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        existing_count = 0
    elif existing_count > 0:
        log(f"[index] Existing collection '{COLLECTION_NAME}' has {existing_count} chunks; scanning indexed document URLs...")
        existing_urls, scan_complete = get_existing_indexed_urls(collection)
        suffix = "" if scan_complete else " (partial/cached)"
        log(f"[index] Found {len(existing_urls)} already-indexed document URL(s) in {DB_DIR}/{suffix}")

    # Scan corpus and determine what needs indexing.
    all_records: list[dict[str, Any]] = list(iter_corpus_records())
    total_docs = len(all_records)
    pending_records: list[dict[str, Any]] = []
    skipped_existing_docs = 0
    for record in all_records:
        url = str(record.get("url") or "").strip()
        if url and url in existing_urls:
            skipped_existing_docs += 1
            continue
        pending_records.append(record)

    new_docs = len(pending_records)
    log(f"[index] Found {skipped_existing_docs} already-indexed documents; {new_docs} new documents to embed (corpus total: {total_docs}).")

    if new_docs == 0:
        log("[index] No new documents to embed. Index is up to date.")
        return

    log(f"[index] Initializing embedding model: {EMBED_MODEL}")
    embedder = TextEmbedding(model_name=EMBED_MODEL)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    processed_docs = 0
    indexed_docs = 0
    chunk_count = 0

    def flush_batch() -> None:
        nonlocal ids, documents, metadatas
        if not documents:
            return
        embeddings = list(embedder.embed(documents))
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=[e.tolist() for e in embeddings],
        )
        ids = []
        documents = []
        metadatas = []

    log("[index] Reading corpus and building chunks for new documents...")
    for record in pending_records:
        processed_docs += 1
        pages = record.get("pages") or []
        url = str(record.get("url") or "").strip()
        base_meta = {
            "title": record.get("title") or "",
            "date": record.get("date") or "",
            "year": record.get("year") or "",
            "doc_type": record.get("doc_type") or "",
            "url": url,
            "filename": record.get("filename") or "",
        }

        doc_chunks = 0
        for page in pages:
            page_num = page.get("page")
            page_num_int = page_num if isinstance(page_num, int) else -1
            text = page.get("text") or ""
            if not isinstance(text, str) or not text.strip():
                continue
            chunks = chunk_text(text)
            for ci, chunk in enumerate(chunks):
                meta = dict(base_meta)
                meta["page"] = page_num_int
                meta["chunk_index"] = ci
                chunk_id = make_chunk_id(url, page_num_int, ci)
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(sanitize_metadata(meta))
                chunk_count += 1
                doc_chunks += 1

                if len(documents) >= BATCH_SIZE:
                    flush_batch()

        if doc_chunks > 0:
            indexed_docs += 1

        if processed_docs % 100 == 0:
            log(f"[index] Processed {processed_docs}/{new_docs} new documents, {chunk_count} chunks so far...")

    flush_batch()
    # Update URL cache so next run can skip these documents.
    seen = load_seen_urls_cache()
    for record in pending_records:
        url = str(record.get("url") or "").strip()
        if url:
            seen.add(url)
    # Also include any URLs discovered from the existing index.
    seen.update(existing_urls)
    save_seen_urls_cache(seen)

    log(
        f"[index] Done. New documents embedded: {indexed_docs}/{new_docs}. "
        f"Chunks upserted: {chunk_count}. DB: {DB_DIR}/ collection={COLLECTION_NAME}"
    )


if __name__ == "__main__":
    main()

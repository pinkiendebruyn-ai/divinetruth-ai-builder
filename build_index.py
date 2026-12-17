#!/usr/bin/env python3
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


def main() -> None:
    log(f"[index] Initializing embedding model: {EMBED_MODEL}")
    embedder = TextEmbedding(model_name=EMBED_MODEL)

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_count = collection.count()
    if existing_count > 0:
        log(f"[index] Existing collection '{COLLECTION_NAME}' has {existing_count} chunks; resetting for clean rebuild.")
        client.delete_collection(COLLECTION_NAME)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    doc_count = 0
    chunk_count = 0
    page_chunk_count = 0

    def flush_batch() -> None:
        nonlocal ids, documents, metadatas
        if not documents:
            return
        embeddings = list(embedder.embed(documents))
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=[e.tolist() for e in embeddings],
        )
        ids = []
        documents = []
        metadatas = []

    log("[index] Reading corpus and building chunks...")
    for record in iter_corpus_records():
        doc_count += 1
        pages = record.get("pages") or []
        base_meta = {
            "title": record.get("title") or "",
            "date": record.get("date") or "",
            "year": record.get("year") or "",
            "doc_type": record.get("doc_type") or "",
            "url": record.get("url") or "",
            "filename": record.get("filename") or "",
        }

        for page in pages:
            page_num = page.get("page")
            text = page.get("text") or ""
            if not isinstance(text, str) or not text.strip():
                continue
            chunks = chunk_text(text)
            for ci, chunk in enumerate(chunks):
                meta = dict(base_meta)
                meta["page"] = page_num if isinstance(page_num, int) else -1
                meta["chunk_index"] = ci
                chunk_id = f"{doc_count}:{meta.get('page', 0)}:{ci}:{chunk_count}"
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(sanitize_metadata(meta))
                chunk_count += 1
                page_chunk_count += 1

                if len(documents) >= BATCH_SIZE:
                    flush_batch()

        if doc_count % 100 == 0:
            log(f"[index] Processed {doc_count} documents, {chunk_count} chunks so far...")

    flush_batch()
    log(f"[index] Done. Documents: {doc_count}. Chunks indexed: {chunk_count}. DB: {DB_DIR}/ collection={COLLECTION_NAME}")


if __name__ == "__main__":
    main()

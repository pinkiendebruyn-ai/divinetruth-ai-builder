#!/usr/bin/env python3
import os
import sys
from typing import Any

import chromadb
from dotenv import load_dotenv
from fastembed import TextEmbedding
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

DB_DIR = "./chroma_db"
COLLECTION_NAME = "divinetruth_corpus"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 8
MAX_CONTEXT_CHARS_PER_CHUNK = 1800

SYSTEM_PROMPT = """You are a careful assistant answering questions about Divine Truth materials.
You must answer strictly from the provided excerpts only.
Do not invent teachings, claims, or details that are not supported by the excerpts.
If the excerpts do not contain enough information, say so clearly.
Cite every factual claim inline using this format: [Title, Date, Page X].
Use the exact metadata shown for each excerpt. If a date is missing, use [Title, n.d., Page X].
Be concise and faithful to the source wording when possible."""


def log(msg: str) -> None:
    print(msg, flush=True)


def load_tiers() -> list[dict[str, str]]:
    load_dotenv()
    tiers = [
        {
            "name": "primary",
            "label": "Primary (NVIDIA NIM)",
            "base_url": os.getenv("PRIMARY_BASE_URL", "https://integrate.api.nvidia.com/v1").strip(),
            "api_key": os.getenv("PRIMARY_API_KEY", "").strip(),
            "model": os.getenv("PRIMARY_MODEL", "nvidia/nemotron-3-ultra-550b-a55b").strip(),
        },
        {
            "name": "secondary",
            "label": "Secondary (AMD Token Lab)",
            "base_url": os.getenv("SECONDARY_BASE_URL", "https://api.tokenlab.amd.com/v1").strip(),
            "api_key": os.getenv("SECONDARY_API_KEY", "").strip(),
            "model": os.getenv("SECONDARY_MODEL", "Qwen 3.8").strip(),
        },
        {
            "name": "tertiary",
            "label": "Tertiary (OpenRouter)",
            "base_url": os.getenv("TERTIARY_BASE_URL", "https://openrouter.ai/api/v1").strip(),
            "api_key": os.getenv("TERTIARY_API_KEY", "").strip(),
            "model": os.getenv("TERTIARY_MODEL", "z-ai/glm-5.3:free").strip(),
        },
    ]
    return tiers


def make_client(cfg: dict[str, str]) -> OpenAI:
    return OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=60.0)


def format_excerpt(meta: dict[str, Any], doc: str, idx: int) -> str:
    title = meta.get("title") or meta.get("filename") or "Untitled"
    date = meta.get("date") or "n.d."
    page = meta.get("page")
    page_label = str(page) if isinstance(page, int) and page > 0 else "?"
    url = meta.get("url") or ""
    snippet = (doc or "").strip()
    if len(snippet) > MAX_CONTEXT_CHARS_PER_CHUNK:
        snippet = snippet[:MAX_CONTEXT_CHARS_PER_CHUNK].rsplit(" ", 1)[0] + " ..."
    return (
        f"[Excerpt {idx}]\n"
        f"Title: {title}\n"
        f"Date: {date}\n"
        f"Page: {page_label}\n"
        f"URL: {url}\n"
        f"Text: {snippet}\n"
    )


def build_context(metadatas: list[dict[str, Any]], documents: list[str]) -> str:
    parts = []
    for i, (meta, doc) in enumerate(zip(metadatas, documents), start=1):
        parts.append(format_excerpt(meta or {}, doc or "", i))
    return "\n".join(parts)


def should_fallback(err: Exception) -> bool:
    if isinstance(err, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    status = getattr(err, "status_code", None)
    if status in (408, 409, 429, 500, 502, 503, 504):
        return True
    msg = str(err).lower()
    markers = ["rate limit", "timeout", "timed out", "temporarily unavailable", "overloaded", "connection"]
    return any(m in msg for m in markers)


def ask_model(question: str, context: str, tiers: list[dict[str, str]]) -> str:
    user_prompt = (
        "Use ONLY the excerpts below to answer the question.\n\n"
        f"Question:\n{question}\n\n"
        f"Excerpts:\n{context}\n\n"
        "Answer with inline citations for every claim in the form [Title, Date, Page X]."
    )

    configured = [t for t in tiers if t.get("api_key") and not t["api_key"].startswith("your_")]
    if not configured:
        raise RuntimeError(
            "No API keys configured. Set PRIMARY_API_KEY, SECONDARY_API_KEY, or TERTIARY_API_KEY in .env."
        )

    errors: list[str] = []
    for i, cfg in enumerate(configured):
        try:
            client = make_client(cfg)
            resp = client.chat.completions.create(
                model=cfg["model"],
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
            )
            content = resp.choices[0].message.content if resp.choices else None
            if not content:
                raise RuntimeError("Empty response from model")
            log(f"[chat] Answered by {cfg['label']} ({cfg['model']})")
            return content.strip()
        except Exception as e:
            errors.append(f"{cfg['name']} ({cfg.get('model')}): {e.__class__.__name__}: {e}")
            has_next = i < len(configured) - 1
            if has_next and should_fallback(e):
                log(f"[chat] {cfg['label']} failed with rate-limit/timeout/connection error; trying next tier...")
                continue
            if has_next:
                log(f"[chat] {cfg['label']} failed; trying next tier...")
                continue
            break

    raise RuntimeError("All configured endpoints failed. " + " | ".join(errors))


def dedupe_sources(metadatas: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for meta in metadatas:
        title = (meta.get("title") or meta.get("filename") or "Untitled").strip()
        url = (meta.get("url") or "").strip()
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        out.append({"title": title, "url": url, "date": (meta.get("date") or "n.d.")})
    return out


def main() -> None:
    tiers = load_tiers()

    if not os.path.isdir(DB_DIR):
        log(f"[chat] Missing {DB_DIR}. Run: python build_index.py")
        sys.exit(1)

    log("[chat] Loading embedding model and vector index...")
    embedder = TextEmbedding(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        log(f"[chat] Collection '{COLLECTION_NAME}' not found. Run: python build_index.py")
        sys.exit(1)

    configured_names = [t["label"] for t in tiers if t.get("api_key") and not t["api_key"].startswith("your_")]
    if configured_names:
        log(f"[chat] Configured tiers: {', '.join(configured_names)}")
    else:
        log("[chat] No API keys configured yet; set keys in .env before asking questions.")

    log(f"[chat] Ready. Retrieval: top {TOP_K} chunks. Ask questions grounded in the Divine Truth corpus.")
    while True:
        try:
            question = input("Ask a question (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        try:
            q_emb = list(embedder.embed([question]))[0].tolist()
            result = collection.query(
                query_embeddings=[q_emb],
                n_results=TOP_K,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            log(f"[chat] Retrieval error: {e}")
            continue

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        if not documents:
            log("[chat] No relevant excerpts found in the index.")
            continue

        context = build_context(metadatas, documents)
        try:
            answer = ask_model(question, context, tiers)
        except Exception as e:
            log(f"[chat] Error: {e}")
            continue

        print("\n" + answer + "\n")
        sources = dedupe_sources(metadatas)
        print("Sources:")
        for s in sources:
            line = f"- {s['title']} ({s['date']})"
            if s["url"]:
                line += f" — {s['url']}"
            print(line)
        print()


if __name__ == "__main__":
    main()

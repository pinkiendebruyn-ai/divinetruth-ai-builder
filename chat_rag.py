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
TOP_K = 5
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


def load_config() -> dict[str, dict[str, str]]:
    load_dotenv()
    primary = {
        "name": "primary",
        "base_url": os.getenv("PRIMARY_BASE_URL", "https://integrate.api.nvidia.com/v1").strip(),
        "api_key": os.getenv("PRIMARY_API_KEY", "").strip(),
        "model": os.getenv("PRIMARY_MODEL", "meta/llama-3.3-70b-instruct").strip(),
    }
    fallback = {
        "name": "fallback",
        "base_url": os.getenv("FALLBACK_BASE_URL", "https://openrouter.ai/api/v1").strip(),
        "api_key": os.getenv("FALLBACK_API_KEY", "").strip(),
        "model": os.getenv("FALLBACK_MODEL", "meta-llama/llama-3.3-70b-instruct:free").strip(),
    }
    return {"primary": primary, "fallback": fallback}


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
    # Some providers surface rate/timeout as generic API errors with status codes.
    status = getattr(err, "status_code", None)
    if status in (408, 409, 429, 500, 502, 503, 504):
        return True
    msg = str(err).lower()
    markers = ["rate limit", "timeout", "timed out", "temporarily unavailable", "overloaded"]
    return any(m in msg for m in markers)


def ask_model(question: str, context: str, cfgs: dict[str, dict[str, str]]) -> str:
    user_prompt = (
        "Use ONLY the excerpts below to answer the question.\n\n"
        f"Question:\n{question}\n\n"
        f"Excerpts:\n{context}\n\n"
        "Answer with inline citations for every claim in the form [Title, Date, Page X]."
    )

    errors: list[str] = []
    for name in ("primary", "fallback"):
        cfg = cfgs[name]
        if not cfg.get("api_key") or cfg["api_key"].startswith("your_"):
            errors.append(f"{name}: missing API key")
            continue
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
            if name == "fallback":
                log("[chat] (Answered via fallback endpoint)")
            return content.strip()
        except Exception as e:
            errors.append(f"{name} ({cfg.get('model')}): {e}")
            if name == "primary" and should_fallback(e):
                log(f"[chat] Primary endpoint failed ({e.__class__.__name__}); trying fallback...")
                continue
            if name == "primary":
                # For non-fallback-worthy primary errors, still try fallback as a resilience measure.
                log(f"[chat] Primary endpoint error; trying fallback...")
                continue
            break

    raise RuntimeError("All endpoints failed. " + " | ".join(errors))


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
    cfgs = load_config()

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

    log("[chat] Ready. Ask questions grounded in the Divine Truth corpus.")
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
            answer = ask_model(question, context, cfgs)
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

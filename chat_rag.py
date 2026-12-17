#!/usr/bin/env python3
import sys

from rag_core import (
    COLLECTION_NAME,
    DB_DIR,
    ask_model,
    build_context,
    configured_tiers,
    dedupe_sources,
    get_collection,
    get_embedder,
    load_tiers,
    log,
    retrieve,
)


def main() -> None:
    tiers = load_tiers()

    try:
        collection = get_collection()
    except Exception:
        log(f"[chat] Missing or invalid {DB_DIR} / collection '{COLLECTION_NAME}'. Run: python build_index.py")
        sys.exit(1)

    log("[chat] Loading embedding model and vector index...")
    embedder = get_embedder()

    active = configured_tiers(tiers)
    if active:
        log(f"[chat] Configured tiers: {', '.join(t['label'] for t in active)}")
    else:
        log("[chat] No API keys configured yet; set keys in .env before asking questions.")

    model_cache: dict[str, list[str]] = {}
    unavailable: set[tuple[str, str]] = set()
    history: list[dict[str, str]] = []

    log("[chat] Ready. Retrieval: top 8 chunks. Ask questions grounded in the Divine Truth corpus.")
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
            result = retrieve(question, collection, embedder, top_k=8)
        except Exception as e:
            log(f"[chat] Retrieval error: {e}")
            continue

        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        if not documents:
            log("[chat] No relevant excerpts found in the index.")
            continue

        context = build_context(metadatas, documents)
        try:
            answer, info = ask_model(question, context, tiers, model_cache, unavailable, history=history)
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

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()

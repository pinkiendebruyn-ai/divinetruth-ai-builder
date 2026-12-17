#!/usr/bin/env python3
import streamlit as st

from rag_core import (
    COLLECTION_NAME,
    DB_DIR,
    ask_model,
    build_context,
    configured_tiers,
    format_clean_date,
    format_clean_title,
    get_collection,
    get_embedder,
    load_tiers,
    retrieve,
    source_kind_label,
)

st.set_page_config(page_title="Divine Truth Archive Assistant", page_icon="📜", layout="wide")

st.title("Divine Truth Archive Assistant")
st.caption(
    "Answers are grounded strictly in the public Divine Truth document archive, with page citations and source links. "
    "This is an independent research prototype and does not alter the original teachings."
)


@st.cache_resource(show_spinner=False)
def load_resources():
    embedder = get_embedder()
    collection = get_collection()
    return embedder, collection


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "model_cache" not in st.session_state:
        st.session_state.model_cache = {}
    if "unavailable_models" not in st.session_state:
        st.session_state.unavailable_models = set()
    if "last_provider" not in st.session_state:
        st.session_state.last_provider = ""


def render_source_excerpts(metadatas: list[dict], documents: list[str]) -> None:
    if not metadatas:
        st.info("No source excerpts were retrieved for this answer.")
        return
    for i, (meta, doc) in enumerate(zip(metadatas, documents), start=1):
        title = format_clean_title(meta.get("filename", ""), meta.get("title", ""))
        date = format_clean_date(meta.get("date", ""), meta.get("filename", ""))
        page = meta.get("page")
        page_label = str(page) if isinstance(page, int) and page > 0 else "?"
        url = meta.get("url") or ""
        kind = source_kind_label(meta)
        st.markdown(f"**{i}. {title}**  ")
        st.markdown(f"{kind} · Date: `{date}` · Page: `{page_label}`")
        if url:
            st.markdown(f"[Open original PDF]({url})")
        snippet = (doc or "").strip()
        if len(snippet) > 1200:
            snippet = snippet[:1200].rsplit(" ", 1)[0] + " ..."
        st.markdown(f"> {snippet.replace(chr(10), '  ' + chr(10) + '> ')}")
        st.divider()


init_state()

with st.sidebar:
    st.header("Search settings")
    year_options = ["All Years"] + [str(y) for y in range(2005, 2024)]
    selected_year = st.selectbox("Year filter", options=year_options, index=0)
    doc_type = st.selectbox("Document type filter", options=["All Types", "Transcripts", "Booklets", "Reference books"], index=0)
    source_priority = st.radio(
        "Source Priority",
        options=["Divine Truth First", "Divine Truth Only", "All Archive Sources (Unweighted)"],
        index=0,
        help="Prioritize direct Divine Truth presentations over external reference works without rebuilding the index.",
    )
    st.caption("Filters apply to retrieval (ChromaDB metadata/year + document type matching).")

    st.divider()
    tiers = load_tiers()
    active = configured_tiers(tiers)
    if active:
        st.markdown("**Configured providers:**")
        for t in active:
            st.markdown(f"- {t['label']}")
    else:
        st.warning("No API keys configured. Add keys to `.env` to ask questions.")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.model_cache = {}
        st.session_state.unavailable_models = set()
        st.session_state.last_provider = ""
        st.rerun()

index_ok = False
embedder = None
collection = None
try:
    with st.spinner("Preparing search index (first-time startup may take ~30 seconds)..."):
        embedder, collection = load_resources()
    index_ok = True
except Exception as e:
    index_ok = False
    st.error(
        f"Could not load the local index (`{DB_DIR}` / collection `{COLLECTION_NAME}`). "
        f"Run `python build_index.py`, extract the built index artifact, or set `CHROMA_DB_URL`. Details: {e}"
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("provider"):
                st.caption(f"Answered by: {msg['provider']}")
            sources = msg.get("sources") or []
            excerpts = msg.get("excerpts") or []
            if sources or excerpts:
                with st.expander("Sources & Exact Excerpts"):
                    if sources:
                        st.markdown("**Sources**")
                        for s in sources:
                            label = f"{s.get('title', 'Untitled')} ({s.get('date', 'n.d.')})"
                            url = s.get("url")
                            if url:
                                st.markdown(f"- [{label}]({url})")
                            else:
                                st.markdown(f"- {label}")
                        st.divider()
                    render_source_excerpts(
                        [e.get("meta", {}) for e in excerpts],
                        [e.get("text", "") for e in excerpts],
                    )

prompt = st.chat_input("Ask a question about the Divine Truth archive...")
if prompt:
    if not index_ok:
        st.stop()

    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the archive and preparing a grounded answer..."):
            result = retrieve(
                prompt,
                collection,
                embedder,
                top_k=8,
                year=selected_year,
                doc_type_filter=doc_type,
                source_priority=source_priority,
            )
            documents = result.get("documents") or []
            metadatas = result.get("metadatas") or []

            if not documents:
                answer = (
                    "I couldn't find relevant excerpts in the selected archive slice for that question. "
                    "You could try broadening the year/type filters or rephrasing the question."
                )
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": [], "excerpts": []})
                st.stop()

            context = build_context(metadatas, documents)
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
                if m.get("role") in {"user", "assistant"} and m.get("content")
            ]

            try:
                answer, info = ask_model(
                    prompt,
                    context,
                    tiers,
                    st.session_state.model_cache,
                    st.session_state.unavailable_models,
                    history=history,
                )
                provider_note = f"{info.get('provider', '')} | model: {info.get('model', '')}".strip(" |")
            except Exception as e:
                answer = f"I ran into an error while generating an answer: {e}"
                provider_note = ""

        st.markdown(answer)
        if provider_note:
            st.caption(provider_note)

        excerpts = [{"meta": m, "text": d} for m, d in zip(metadatas, documents)]
        sources = []
        seen = set()
        for meta in metadatas:
            title = format_clean_title(meta.get("filename", ""), meta.get("title", ""))
            date = format_clean_date(meta.get("date", ""), meta.get("filename", ""))
            url = meta.get("url") or ""
            key = (title, url, date)
            if key in seen:
                continue
            seen.add(key)
            sources.append({"title": title, "date": date, "url": url})

        with st.expander("Sources & Exact Excerpts"):
            if sources:
                st.markdown("**Sources**")
                for s in sources:
                    label = f"{s['title']} ({s['date']})"
                    if s["url"]:
                        st.markdown(f"- [{label}]({s['url']})")
                    else:
                        st.markdown(f"- {label}")
                st.divider()
            render_source_excerpts(metadatas, documents)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "excerpts": excerpts,
            "provider": provider_note,
        }
    )

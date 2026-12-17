#!/usr/bin/env python3
import os
import re
import shutil
import tarfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import chromadb
import requests
from dotenv import load_dotenv
from fastembed import TextEmbedding
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

DB_DIR = "./chroma_db"
COLLECTION_NAME = "divinetruth_corpus"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 8
MAX_CONTEXT_CHARS_PER_CHUNK = 1800

EXCLUDED_MODEL_PATTERNS = (
    "embed",
    "rerank",
    "whisper",
    "tts",
    "flux",
    "sdxl",
    "clip",
    "vision",
    "image",
    "audio",
    "guard",
    "safety",
    "decision",
    "reward",
    "parse",
)
PREFERRED_KEYWORDS = ("nemotron", "deepseek", "qwen", "llama-3.3", "gemma", "glm")

SYSTEM_PROMPT = """You are a warm, knowledgeable assistant helping people explore the Divine Truth archive.
Answer in a natural, conversational tone (not disconnected bullet points), while staying faithful to the sources.

Use ONLY the provided excerpts as your source of truth.
Do not invent teachings, claims, or details that are not supported by the excerpts.
If the excerpts do not contain enough information, say so clearly and gently.

Source context matters:
- Direct Divine Truth presentations are materials associated with Jesus & Mary (AJ Miller and Mary Luck), often indicated by "jesmm"/"dt" in metadata.
- External reference works included in the archive (e.g., Swedenborg, Padgett, other published books, often indicated by "pubpi" or book-published metadata) are historical/reference materials, not direct Divine Truth presentations. When relevant, make this distinction clear.

Cite every factual claim inline using clean brackets in this exact style: [Clean Title, Year/Date, p. X].
Use the exact clean title/date/page shown for each excerpt. If a date is unknown, use the year or n.d. as shown.
When helpful, weave citations naturally into sentences rather than dumping a list."""


def log(msg: str) -> None:
    print(msg, flush=True)


def load_tiers() -> list[dict[str, str]]:
    load_dotenv()
    return [
        {
            "name": "primary",
            "label": "Primary (NVIDIA NIM)",
            "base_url": os.getenv("PRIMARY_BASE_URL", "https://integrate.api.nvidia.com/v1").strip(),
            "api_key": os.getenv("PRIMARY_API_KEY", "").strip(),
        },
        {
            "name": "secondary",
            "label": "Secondary (AMD Token Lab)",
            "base_url": os.getenv("SECONDARY_BASE_URL", "https://developer.amd.com.cn/radeon/api/v1").strip(),
            "api_key": os.getenv("SECONDARY_API_KEY", "").strip(),
        },
        {
            "name": "tertiary",
            "label": "Tertiary (OpenRouter)",
            "base_url": os.getenv("TERTIARY_BASE_URL", "https://openrouter.ai/api/v1").strip(),
            "api_key": os.getenv("TERTIARY_API_KEY", "").strip(),
        },
    ]


def configured_tiers(tiers: list[dict[str, str]]) -> list[dict[str, str]]:
    return [t for t in tiers if t.get("api_key") and not t["api_key"].startswith("your_")]


def make_client(cfg: dict[str, str]) -> OpenAI:
    return OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"], timeout=60.0)


def status_code(err: Exception) -> int | None:
    code = getattr(err, "status_code", None)
    if isinstance(code, int):
        return code
    resp = getattr(err, "response", None)
    code = getattr(resp, "status_code", None)
    return code if isinstance(code, int) else None


def is_openrouter(cfg: dict[str, str]) -> bool:
    return "openrouter.ai" in (cfg.get("base_url") or "").lower()


def is_model_unavailable_error(err: Exception) -> bool:
    code = status_code(err)
    if code in (400, 404, 408, 409, 429):
        return True
    if isinstance(err, (RateLimitError, APITimeoutError, APIConnectionError)):
        return True
    msg = str(err).lower()
    markers = [
        "rate limit",
        "timeout",
        "timed out",
        "not found",
        "does not exist",
        "deprecated",
        "unsupported",
        "unavailable",
        "connection",
    ]
    return any(m in msg for m in markers)


def rank_models(model_ids: list[str]) -> list[str]:
    def score(mid: str) -> tuple[int, int, str]:
        lower = mid.lower()
        for i, kw in enumerate(PREFERRED_KEYWORDS):
            if kw in lower:
                return (0, i, lower)
        return (1, 0, lower)

    return sorted(model_ids, key=score)


def discover_models(cfg: dict[str, str]) -> list[str]:
    client = make_client(cfg)
    listed = client.models.list()
    data = getattr(listed, "data", None) or []
    ids: list[str] = []
    for m in data:
        mid = getattr(m, "id", "") or ""
        if not isinstance(mid, str) or not mid.strip():
            continue
        mid = mid.strip()
        lower = mid.lower()
        if any(p in lower for p in EXCLUDED_MODEL_PATTERNS):
            continue
        if is_openrouter(cfg):
            if not (lower.endswith(":free") or lower == "openrouter/free"):
                continue
        ids.append(mid)

    seen: set[str] = set()
    uniq: list[str] = []
    for mid in ids:
        if mid not in seen:
            seen.add(mid)
            uniq.append(mid)
    return rank_models(uniq)


def get_models_for_tier(
    cfg: dict[str, str],
    cache: dict[str, list[str]],
) -> list[str]:
    name = cfg["name"]
    if name in cache:
        return cache[name]
    try:
        models = discover_models(cfg)
        cache[name] = models
        if models:
            preview = ", ".join(models[:5])
            more = "" if len(models) <= 5 else f", ... (+{len(models) - 5} more)"
            log(f"[chat] {cfg['label']}: discovered {len(models)} model(s): {preview}{more}")
        else:
            log(f"[chat] {cfg['label']}: no usable chat models discovered.")
    except Exception as e:
        cache[name] = []
        log(f"[chat] {cfg['label']}: model discovery failed ({e.__class__.__name__}: {e})")
    return cache[name]


def format_clean_date(date: str = "", filename: str = "") -> str:
    d = (date or "").strip()
    if d and d.lower() not in {"unknown", "n.d.", "none", "null", ""}:
        return d
    source = filename or ""
    m = re.search(r"((?:19|20)\d{2})(\d{2})(\d{2})", source)
    if m:
        return m.group(1)
    m = re.search(r"\b((?:17|18|19|20)\d{2})\b", source)
    if m:
        return m.group(1)
    return "n.d."


def format_clean_title(filename: str = "", title: str = "") -> str:
    source = (filename or title or "").strip()
    if not source:
        return "Untitled"
    base = re.sub(r"\.pdf$", "", source, flags=re.IGNORECASE)
    parts = [p.strip() for p in base.split("--") if p.strip()]
    candidate = ""
    if len(parts) >= 2:
        last = parts[-1]
        if re.fullmatch(r"[a-z]{2}(?:[-_][a-z0-9]+)*", last, re.IGNORECASE) or last.lower() in {"en", "es"}:
            candidate = "--".join(parts[1:-1]) if len(parts) > 2 else parts[0]
        else:
            candidate = "--".join(parts[1:])
    elif len(parts) == 1:
        candidate = parts[0]

    candidate = re.sub(r"[_]+", " ", candidate).strip(" -_")
    # If we accidentally kept the prefix code, try title.
    if not candidate or re.fullmatch(r"[\d\-\s]+", candidate) or re.fullmatch(r"[a-z0-9\-]+", candidate, re.IGNORECASE) and len(candidate) > 30 and " " not in candidate:
        # try to salvage from title
        t = (title or "").strip()
        tbase = re.sub(r"\.pdf$", "", t, flags=re.IGNORECASE)
        tparts = [p.strip() for p in tbase.split("--") if p.strip()]
        if len(tparts) >= 2:
            candidate = tparts[-1] if not re.fullmatch(r"[a-z]{2}(?:[-_][a-z0-9]+)*", tparts[-1], re.IGNORECASE) else (tparts[-2] if len(tparts) >= 2 else tparts[-1])
            candidate = re.sub(r"[_]+", " ", candidate).strip(" -_")
        elif t:
            candidate = re.sub(r"[_]+", " ", t).strip(" -_")
    if not candidate:
        candidate = re.sub(r"[_]+", " ", (title or filename or "Untitled")).strip(" -_")
    return candidate or "Untitled"


def is_external_reference(meta: dict[str, Any]) -> bool:
    """Identify external reference books/materials (not direct Divine Truth presentations)."""
    filename = str(meta.get("filename", "") or "").lower()
    doc_type = str(meta.get("doc_type", "") or "").lower()
    hay = f"{filename} {doc_type}"
    if "pubpi" in hay or "bkswed" in hay or "book-published" in hay:
        return True
    # Direct Divine Truth presentations are typically marked with jesmm / -dt-.
    has_dt_marker = "jesmm" in hay or "-dt-" in hay
    return not has_dt_marker


def is_reference_work(meta: dict[str, Any]) -> bool:
    return is_external_reference(meta)


def source_kind_label(meta: dict[str, Any]) -> str:
    return "External reference work" if is_reference_work(meta) else "Divine Truth presentation"


def citation_label(meta: dict[str, Any]) -> str:
    title = format_clean_title(meta.get("filename", ""), meta.get("title", ""))
    date = format_clean_date(meta.get("date", ""), meta.get("filename", ""))
    page = meta.get("page")
    page_label = str(page) if isinstance(page, int) and page > 0 else "?"
    return f"[{title}, {date}, p. {page_label}]"


def format_excerpt(meta: dict[str, Any], doc: str, idx: int) -> str:
    clean_title = format_clean_title(meta.get("filename", ""), meta.get("title", ""))
    clean_date = format_clean_date(meta.get("date", ""), meta.get("filename", ""))
    page = meta.get("page")
    page_label = str(page) if isinstance(page, int) and page > 0 else "?"
    url = meta.get("url") or ""
    snippet = (doc or "").strip()
    if len(snippet) > MAX_CONTEXT_CHARS_PER_CHUNK:
        snippet = snippet[:MAX_CONTEXT_CHARS_PER_CHUNK].rsplit(" ", 1)[0] + " ..."
    kind = source_kind_label(meta)
    return (
        f"[Excerpt {idx}]\n"
        f"Clean Title: {clean_title}\n"
        f"Date: {clean_date}\n"
        f"Page: {page_label}\n"
        f"Source Kind: {kind}\n"
        f"URL: {url}\n"
        f"Citation: {citation_label(meta)}\n"
        f"Text: {snippet}\n"
    )


def build_context(metadatas: list[dict[str, Any]], documents: list[str]) -> str:
    parts = []
    for i, (meta, doc) in enumerate(zip(metadatas, documents), start=1):
        parts.append(format_excerpt(meta or {}, doc or "", i))
    return "\n".join(parts)


def ask_model(
    question: str,
    context: str,
    tiers: list[dict[str, str]],
    model_cache: dict[str, list[str]],
    unavailable: set[tuple[str, str]],
    history: list[dict[str, str]] | None = None,
) -> str:
    history = history or []
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # include last 4 turns (8 messages) of conversation for natural follow-ups
    for msg in history[-8:]:
        role = msg.get("role")
        content = msg.get("content", "")
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})

    user_prompt = (
        "Use ONLY the excerpts below to answer the question.\n"
        "Write warmly and conversationally. Distinguish Divine Truth presentations from external reference works when relevant.\n"
        "Cite every factual claim inline using [Clean Title, Year/Date, p. X].\n\n"
        f"Question:\n{question}\n\n"
        f"Excerpts:\n{context}"
    )
    messages.append({"role": "user", "content": user_prompt})

    active_tiers = configured_tiers(tiers)
    if not active_tiers:
        raise RuntimeError(
            "No API keys configured. Set PRIMARY_API_KEY, SECONDARY_API_KEY, or TERTIARY_API_KEY in .env."
        )

    errors: list[str] = []
    for cfg in active_tiers:
        models = get_models_for_tier(cfg, model_cache)
        candidates = [m for m in models if (cfg["name"], m) not in unavailable]
        if not candidates:
            errors.append(f"{cfg['name']}: no available models")
            continue

        client = make_client(cfg)
        for model_id in candidates:
            try:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    temperature=0.2,
                )
                content = resp.choices[0].message.content if resp.choices else None
                if not content:
                    raise RuntimeError("Empty response from model")
                info = {"provider": cfg["label"], "model": model_id}
                log(f"[chat] Answered by {cfg['label']} | model: {model_id}")
                return content.strip(), info
            except Exception as e:
                code = status_code(e)
                unavailable.add((cfg["name"], model_id))
                code_label = f" status={code}" if code is not None else ""
                errors.append(
                    f"{cfg['name']}/{model_id}:{code_label} {e.__class__.__name__}: {e}"
                )
                log(
                    f"[chat] {cfg['label']} model '{model_id}' unavailable ({e.__class__.__name__}{code_label}); trying next model/provider..."
                )
                continue

    raise RuntimeError("All configured providers/models failed. " + " | ".join(errors[-6:]))


def dedupe_sources(metadatas: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for meta in metadatas:
        title = format_clean_title(meta.get("filename", ""), meta.get("title", ""))
        url = (meta.get("url") or "").strip()
        date = format_clean_date(meta.get("date", ""), meta.get("filename", ""))
        key = (title, url, date)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "title": title,
                "url": url,
                "date": date,
                "page": meta.get("page"),
                "source_kind": source_kind_label(meta),
                "citation": citation_label(meta),
            }
        )
    return out


def _secret_or_env(name: str) -> str:
    """Read config from Streamlit secrets (when available) or environment variables."""
    # Environment/.env takes precedence for local overrides, but st.secrets is also checked.
    val = os.getenv(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st  # type: ignore

        secrets = getattr(st, "secrets", None)
        if secrets is not None and name in secrets:
            secret_val = secrets.get(name)
            if secret_val:
                return str(secret_val).strip()
    except Exception:
        pass
    return ""


def _is_github_release_asset_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    return parsed.netloc.lower() == "github.com" and "/releases/download/" in parsed.path


def _github_asset_api_url(url: str, token: str) -> str | None:
    """Resolve a GitHub browser download URL to the releases asset API endpoint."""
    try:
        parsed = urlparse(url)
        parts = [x for x in parsed.path.split("/") if x]
        # owner/repo/releases/download/tag/asset...
        if len(parts) < 6 or parts[2] != "releases" or parts[3] != "download":
            return None
        owner, repo = parts[0], parts[1]
        tag = parts[4]
        asset_name = "/".join(parts[5:])
        if not asset_name:
            return None
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        api = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"
        resp = requests.get(api, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json() or {}
        for asset in data.get("assets") or []:
            if asset.get("name") == asset_name and asset.get("id"):
                return f"https://api.github.com/repos/{owner}/{repo}/releases/assets/{asset['id']}"
        return None
    except Exception:
        return None


def _download_headers(token: str, use_api_asset: bool) -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/octet-stream"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-GitHub-Api-Version"] = "2022-11-28"
    return headers


def _open_download_response(url: str, token: str = "") -> requests.Response:
    """Open a streaming download response, preferring GitHub asset API when tokenized."""
    headers = _download_headers(token, use_api_asset=False)
    download_url = url
    used_api_asset = False

    if token and _is_github_release_asset_url(url):
        api_url = _github_asset_api_url(url, token)
        if api_url:
            download_url = api_url
            used_api_asset = True
            headers = _download_headers(token, use_api_asset=True)
        else:
            headers = _download_headers(token, use_api_asset=False)

    resp = requests.get(
        download_url,
        headers=headers,
        stream=True,
        timeout=(30, 300),
        allow_redirects=True,
    )

    if (
        resp.status_code == 404
        and token
        and _is_github_release_asset_url(url)
        and not used_api_asset
    ):
        resp.close()
        api_url = _github_asset_api_url(url, token)
        if api_url:
            resp = requests.get(
                api_url,
                headers=_download_headers(token, use_api_asset=True),
                stream=True,
                timeout=(30, 300),
                allow_redirects=True,
            )
    return resp


def _looks_like_html(content_type: str, first_bytes: bytes) -> bool:
    ct = (content_type or "").lower()
    prefix = first_bytes.lstrip().lower()
    return (
        "text/html" in ct
        or "application/xhtml" in ct
        or prefix.startswith(b"<!doctype html")
        or prefix.startswith(b"<html")
        or prefix.startswith(b"<head")
        or prefix.startswith(b"<body")
    )


class _ResponseRawStream:
    """File-like wrapper for streaming requests response bytes into tarfile."""

    def __init__(self, response: requests.Response, first_chunk: bytes = b"", chunk_size: int = 1024 * 1024):
        self._response = response
        self._iter = response.iter_content(chunk_size=chunk_size)
        self._buffer = bytearray(first_chunk)
        self._closed = False

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            return b""
        if size is None or size < 0:
            while True:
                try:
                    chunk = next(self._iter)
                except StopIteration:
                    break
                if chunk:
                    self._buffer.extend(chunk)
            data = bytes(self._buffer)
            self._buffer.clear()
            return data

        while len(self._buffer) < size:
            try:
                chunk = next(self._iter)
            except StopIteration:
                break
            if chunk:
                self._buffer.extend(chunk)

        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._response.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _validate_download_response(resp: requests.Response) -> bytes:
    """Validate response is a gzip tar stream; return first bytes for magic inspection."""
    if resp.status_code >= 400:
        body = resp.content[:200]
        preview = body.decode("utf-8", errors="replace")
        raise RuntimeError(
            "Failed to download chroma index "
            f"(HTTP {resp.status_code}, final URL: {resp.url}). "
            f"Response preview: {preview!r}"
        )

    first = b""
    for chunk in resp.iter_content(chunk_size=64 * 1024):
        if chunk:
            first = bytes(chunk)
            break

    if not first:
        raise RuntimeError(
            "Failed to download chroma index: empty response "
            f"(HTTP {resp.status_code}, final URL: {resp.url})."
        )

    content_type = resp.headers.get("Content-Type", "")
    if _looks_like_html(content_type, first):
        # Read a small preview for diagnosis without consuming the whole body.
        preview_bytes = bytearray(first)
        for chunk in resp.iter_content(chunk_size=8192):
            if not chunk:
                continue
            preview_bytes.extend(chunk)
            if len(preview_bytes) >= 400:
                break
        preview = bytes(preview_bytes[:200]).decode("utf-8", errors="replace")
        raise RuntimeError(
            "Downloaded content is HTML, not a gzip archive. "
            f"HTTP {resp.status_code}, final URL: {resp.url}, content-type: {content_type!r}. "
            f"Response preview: {preview!r}. "
            "Check CHROMA_DB_URL/GITHUB_TOKEN permissions."
        )

    if not first.startswith(b"\x1f\x8b"):
        preview = first[:200].decode("utf-8", errors="replace")
        raise RuntimeError(
            "Downloaded content is not a gzip archive (missing gzip magic bytes). "
            f"HTTP {resp.status_code}, final URL: {resp.url}, content-type: {content_type!r}. "
            f"Response preview: {preview!r}"
        )

    return first


def _safe_extract_tar_stream(resp: requests.Response, target_dir: Path, first_chunk: bytes) -> None:
    """Stream-extract a tar.gz response into target_dir without saving archive to disk."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()
    with _ResponseRawStream(resp, first_chunk=first_chunk) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                member_path = (target_root / member.name).resolve()
                if not str(member_path).startswith(str(target_root) + os.sep) and member_path != target_root:
                    raise RuntimeError(f"Unsafe path in archive: {member.name}")
                tar.extract(member, path=target_dir)


def ensure_chroma_db(db_dir: str = DB_DIR) -> str:
    """Ensure the ChromaDB directory exists and is non-empty; download if configured."""
    db_path = Path(db_dir)
    if db_path.exists() and any(db_path.iterdir()):
        return str(db_path)

    load_dotenv()
    url = _secret_or_env("CHROMA_DB_URL")
    token = _secret_or_env("GITHUB_TOKEN")

    if not url:
        raise FileNotFoundError(
            f"Missing {db_dir}/ and CHROMA_DB_URL is not configured. "
            "Set CHROMA_DB_URL (and GITHUB_TOKEN for private GitHub release assets) "
            "or provide the prebuilt chroma_db folder locally."
        )

    log(f"[index] {db_dir} missing/empty. Downloading prebuilt index...")
    parent = db_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging_path = parent / f".{db_path.name}.tmp-download"
    backup_path = parent / f".{db_path.name}.backup"

    # Clean stale temp dirs from previous failed attempts.
    if staging_path.exists():
        shutil.rmtree(staging_path, ignore_errors=True)
    if backup_path.exists():
        shutil.rmtree(backup_path, ignore_errors=True)

    resp: requests.Response | None = None
    try:
        resp = _open_download_response(url, token=token)
        first_chunk = _validate_download_response(resp)

        staging_path.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar_stream(resp, staging_path, first_chunk=first_chunk)
        resp.close()
        resp = None

        # Accept either an archive containing chroma_db/ or the DB contents directly.
        candidate = staging_path / db_path.name
        source_dir = candidate if candidate.exists() and candidate.is_dir() else staging_path
        if not any(source_dir.iterdir()):
            raise RuntimeError(f"Downloaded index archive did not produce a valid {db_dir}/ directory.")

        if db_path.exists():
            db_path.replace(backup_path)
        try:
            if source_dir == candidate:
                shutil.move(str(source_dir), str(db_path))
            else:
                shutil.move(str(staging_path), str(db_path))
        except Exception:
            if backup_path.exists() and not db_path.exists():
                try:
                    backup_path.replace(db_path)
                except Exception:
                    pass
            raise

        if backup_path.exists():
            shutil.rmtree(backup_path, ignore_errors=True)

    except Exception:
        # Leave no half-extracted index behind.
        try:
            if resp is not None:
                resp.close()
        except Exception:
            pass
        if staging_path.exists():
            shutil.rmtree(staging_path, ignore_errors=True)
        if db_path.exists() and not any(db_path.iterdir()):
            shutil.rmtree(db_path, ignore_errors=True)
        raise
    finally:
        if staging_path.exists():
            shutil.rmtree(staging_path, ignore_errors=True)

    if not db_path.exists() or not any(db_path.iterdir()):
        raise RuntimeError(f"Downloaded index archive did not produce a valid {db_dir}/ directory.")

    log(f"[index] Index ready at {db_dir}/")
    return str(db_path)


def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=EMBED_MODEL)


def get_collection() -> Any:
    ensure_chroma_db(DB_DIR)
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_collection(COLLECTION_NAME)


def matches_doc_type(meta: dict[str, Any], doc_type_filter: str) -> bool:
    if not doc_type_filter or doc_type_filter == "All Types":
        return True
    hay = " ".join(
        str(meta.get(k, "") or "") for k in ("doc_type", "filename", "title", "url")
    ).lower()
    if doc_type_filter == "Transcripts":
        return "transcript" in hay
    if doc_type_filter == "Booklets":
        return "booklet" in hay
    if doc_type_filter == "Reference books":
        return ("book" in hay and "booklet" not in hay) or "pubpi" in hay or "published" in hay
    return True


def retrieve(
    question: str,
    collection: Any,
    embedder: TextEmbedding,
    top_k: int = TOP_K,
    year: str | None = None,
    doc_type_filter: str = "All Types",
    source_priority: str = "Divine Truth First",
) -> dict[str, list[Any]]:
    q_emb = list(embedder.embed([question]))[0].tolist()
    where = None
    if year and year != "All Years":
        where = {"year": str(year)}

    # Candidate pool sizes by mode.
    if source_priority == "Divine Truth Only":
        fetch_k = 30
    elif source_priority == "Divine Truth First":
        fetch_k = 24
    else:
        # "All Archive Sources (Unweighted)" or unknown mode
        fetch_k = top_k
    # Fetch extra when post-filtering by type.
    if doc_type_filter and doc_type_filter != "All Types":
        fetch_k = max(fetch_k, top_k * 5)
    fetch_k = max(fetch_k, top_k)

    query_kwargs: dict[str, Any] = {
        "query_embeddings": [q_emb],
        "n_results": fetch_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        query_kwargs["where"] = where

    result = collection.query(**query_kwargs)
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    candidates: list[tuple[str, dict[str, Any], float]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        meta = meta or {}
        if not matches_doc_type(meta, doc_type_filter):
            continue
        candidates.append((doc or "", meta, dist))

    selected: list[tuple[str, dict[str, Any], float]] = []
    if source_priority == "Divine Truth Only":
        for item in candidates:
            if not is_external_reference(item[1]):
                selected.append(item)
            if len(selected) >= top_k:
                break
    elif source_priority == "Divine Truth First":
        dt = [c for c in candidates if not is_external_reference(c[1])]
        ext = [c for c in candidates if is_external_reference(c[1])]
        # Up to 6 DT + up to 2 external, then fill remaining slots from either pool.
        selected.extend(dt[:6])
        selected.extend(ext[:2])
        if len(selected) < top_k:
            used = set(id(x) for x in selected)
            for item in dt[6:] + ext[2:]:
                if id(item) in used:
                    continue
                selected.append(item)
                if len(selected) >= top_k:
                    break
        selected = selected[:top_k]
    else:
        # "All Archive Sources (Unweighted)" (default fallback): raw top semantic matches.
        selected = candidates[:top_k]

    return {
        "documents": [d for d, _, _ in selected],
        "metadatas": [m for _, m, _ in selected],
        "distances": [dist for _, _, dist in selected],
    }


# Backward-compatible alias
def retrieve_chunks(*args: Any, **kwargs: Any) -> dict[str, list[Any]]:
    return retrieve(*args, **kwargs)


def query_corpus(*args: Any, **kwargs: Any) -> dict[str, list[Any]]:
    return retrieve(*args, **kwargs)

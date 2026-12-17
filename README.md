# Divine Truth AI Assistant & Corpus Builder

This project extracts and structures publicly available transcripts, booklets, and outlines from the Divine Truth document archive into a clean, metadata-indexed `.jsonl` corpus, then provides a citation-backed Retrieval-Augmented Generation (RAG) search/chat prototype.

The goal is to help visitors and researchers explore the materials with exact source document/page references, without altering the teachings. This is an independent research prototype intended to be gifted to the Divine Truth site operators.

## What is in this repository

- `extract_codespace.py` — Playwright + PyMuPDF crawler/extractor for the public Divine Truth archive.
- `divinetruth_corpus.jsonl` — extracted corpus (JSONL, one document per line). Also split into `divinetruth_corpus_part1.jsonl` and `divinetruth_corpus_part2.jsonl`.
- `build_index.py` — chunks corpus text and builds a local ChromaDB vector index (`./chroma_db`) using lightweight ONNX embeddings (`fastembed`, no PyTorch).
- `chat_rag.py` — terminal Q&A over the indexed corpus with citations.
- `app.py` — Streamlit web UI (chat + year/type filters + source excerpts).
- `rag_core.py` — shared retrieval/model/citation logic used by CLI and web app.
- `.github/workflows/build-index.yml` — GitHub Actions workflow to build `chroma_db` and publish it as an artifact.
- `run_app.bat` / `run_app.sh` — one-click local launchers (create venv, install deps on first run, create `.env`, start app).

## Quick start (local machine, recommended)

### 1. Prerequisites

- Python 3.11+ installed and available as `python` (Windows) / `python3` (macOS/Linux)
- Internet access (for first-time dependency install and LLM API calls)
- At least one LLM API key (NVIDIA NIM, AMD, or OpenRouter)

### 2. Download the project

- Git: `git clone https://github.com/pinkiendebruyn-ai/divinetruth-ai-builder.git`
- Or download ZIP from GitHub and extract it.

### 3. Get the vector index (`chroma_db/`)

The app needs the local Chroma index folder (`chroma_db/`). Choose one:

**Option A (recommended): download prebuilt index from GitHub Releases**
1. Open the repository **Releases** page.
2. Open release **`v1.0-index`** (“Prebuilt ChromaDB Index”).
3. Download `chroma_db.tar.gz`.
4. Extract it so the `chroma_db/` folder sits in the project root (same folder as `app.py`).

**Option B: build locally**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python build_index.py
```
The full build can take ~10–15 minutes on a typical CPU.

### 4. Run the app (one click)

- **Windows:** double-click `run_app.bat`
- **macOS/Linux:** run `./run_app.sh` (or `bash run_app.sh`)

The launcher will:
- create `.venv` if missing
- install dependencies on first run
- create `.env` from `.env.example` if missing
- start Streamlit (`app.py`)

### 5. Add API key(s)

Edit `.env` (created automatically on first launcher run) and set at least one key:

```env
PRIMARY_BASE_URL=https://integrate.api.nvidia.com/v1
PRIMARY_API_KEY=your_key_here
SECONDARY_BASE_URL=https://developer.amd.com.cn/radeon/api/v1
SECONDARY_API_KEY=
TERTIARY_BASE_URL=https://openrouter.ai/api/v1
TERTIARY_API_KEY=
```

Notes:
- You only need one working provider key.
- The app discovers available chat models live and falls back across providers/models on 404/400/429/timeout/connection errors.
- `.env` is gitignored (do not commit keys).

## Manual run (alternative)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Windows PowerShell: Copy-Item .env.example .env
# edit .env with your API key(s)
python -m streamlit run app.py
```

Terminal chat mode:
```bash
python chat_rag.py
```

## How the RAG prototype behaves

- Retrieves top relevant chunks from the local Chroma index (with year/type filters in the web UI).
- Sends retrieved excerpts to a configured OpenAI-compatible endpoint.
- Instructs the model to answer only from provided excerpts and cite claims inline as `[Clean Title, Year/Date, p. X]`.
- Distinguishes direct Divine Truth presentations from external reference works included in the archive.
- Shows source links and retrieved excerpts in the UI.

## Rebuilding / updating the corpus

### Extract corpus (Codespace/Linux recommended for Playwright setup)

```bash
pip install -r requirements.txt
playwright install chromium --with-deps
python extract_codespace.py
```

`extract_codespace.py` resumes safely using existing `divinetruth_corpus.jsonl` rows and does not save raw PDFs to disk.

### Build index

```bash
python build_index.py
```

## GitHub Actions index build

The workflow `.github/workflows/build-index.yml` can be run manually (Actions → “Build Chroma index” → “Run workflow”). It builds `chroma_db` and uploads:
- `chroma-db` artifact (`chroma_db.tar.gz`)
- `build-index-log` artifact

For manual downloads, prefer the permanent release asset: **Releases → `v1.0-index` → `chroma_db.tar.gz`**.

## Repository notes

- Large generated files are ignored by `.gitignore` (`*.jsonl`, `*.pdf`, `*.db`, `*.sqlite3`, `chroma_db/`, `.env`, logs, virtual envs).
- `divinetruth_corpus*.jsonl` files are currently present in this repository snapshot; keep GitHub file-size limits in mind when updating/pushing large corpus files.
- `What Is Divine Truth.txt` and `robots.txt` are included as project/reference files.

## Troubleshooting

- **`Python was not found`**: install Python 3.11+ and ensure PATH is enabled.
- **`Missing chroma_db` / index errors**: download `chroma_db.tar.gz` from Releases (`v1.0-index`) and extract it, or run `python build_index.py`.
- **No answer / provider errors**: verify `.env` has at least one valid API key and internet access.
- **Slow first run**: dependency install and model/index loading can take time on first launch.
- **ONNX CPU warning (`GetPciBusId`)**: harmless on machines without a GPU.

# DocuMind AI

DocuMind AI is a full-stack, retrieval-augmented generation (RAG) application for asking questions about PDF documents. Users upload a PDF, the FastAPI backend extracts and chunks its text, generates embeddings, stores them in ChromaDB, retrieves relevant passages, and asks a language model to produce a grounded answer. The React frontend displays the answer together with its source passages and page numbers.

## Features

- PDF upload and text extraction
- Page-aware text chunking
- Hugging Face embedding generation
- Document-scoped hybrid retrieval with ChromaDB, BM25, and RRF
- Cross-encoder reranking with hybrid fallback on model failure
- Deterministic source tags and fail-closed citation enforcement
- Versioned, startup-validated prompts with per-request version logging
- Context-grounded answers from a hosted language model
- Source passages, page numbers, and hybrid retrieval ranks
- Vector database statistics
- Retrieval and answer evaluation endpoints
- A 150-case, page-grounded golden evaluation corpus
- Offline faithfulness evaluation with durable per-case checkpoints
- Responsive React and Tailwind CSS interface
- Loading, success, and error states

## Tech stack

### Backend

- Python 3.11
- FastAPI and Uvicorn
- PyMuPDF for PDF text extraction
- Hugging Face Inference API for embeddings and answer generation
- ChromaDB for local vector storage
- Sentence Transformers for local cross-encoder reranking
- PyYAML for safe prompt configuration loading
- HTTPX/FastAPI TestClient for in-process production-route evaluation

### Frontend

- React
- Vite
- Tailwind CSS
- Browser `fetch` API

## Architecture flow

```text
PDF upload
    -> FastAPI validates and stores the PDF
    -> PyMuPDF extracts page text
    -> Text is split into page-aware chunks
    -> Hugging Face creates embeddings
    -> ChromaDB stores chunks, metadata, and vectors

Question
    -> Frontend sends the selected upload's document ID
    -> Hugging Face creates a question embedding
    -> ChromaDB retrieves semantic candidates from that document
    -> BM25 retrieves keyword candidates from that document
    -> Reciprocal Rank Fusion combines both ranked lists
    -> A local cross-encoder reranks the top hybrid candidates
    -> The final chunks receive stable source tags and become LLM context
    -> The LLM generates an answer with citations such as [S1]
    -> The backend validates tags and rejects incompletely cited answers
    -> The response and server log record the active prompt version
    -> React displays the answer and sources
```

## Folder structure

```text
DocuMind AI/
|-- backend/
|   |-- app/
|   |   |-- api/          # FastAPI route modules
|   |   |-- core/         # Environment-based configuration
|   |   |-- schemas/      # Request and response models
|   |   |-- services/     # PDF, chunking, embedding, RAG, and evaluation logic
|   |   `-- main.py       # FastAPI application entry point
|   |-- data/             # Local uploads and ChromaDB data (not committed)
|   |-- config/           # Versioned prompt configuration
|   |-- .env.example
|   |-- .python-version
|   `-- requirements.txt
|-- frontend/
|   |-- src/
|   |   |-- api/          # Centralized backend API calls
|   |   |-- components/   # Upload, chat, sources, and stats components
|   |   `-- App.jsx
|   |-- .env.example
|   `-- package.json
|-- eval/
|   |-- fixtures/         # Three original, non-confidential benchmark PDFs
|   |-- golden_dataset.jsonl
|   |-- eval_config.yaml  # Provisional CI threshold and PR sample size
|   |-- run_eval.py       # Production-route batch evaluator
|   |-- check_quality_gate.py
|   `-- README.md         # Corpus schema, contents, and licensing
|-- .github/workflows/eval.yml
|-- .gitignore
`-- README.md
```

## Backend setup

From the project root:

```powershell
cd backend
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `backend/.env` and replace the placeholder token with your Hugging Face token. Never commit this file.

Start the API:

```powershell
uvicorn app.main:app --reload
```

The backend runs at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Frontend setup

In another terminal, from the project root:

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

The Vite development server normally runs at `http://localhost:5173`.

## Environment variables

### Backend (`backend/.env`)

| Variable | Purpose | Local example |
|---|---|---|
| `HF_TOKEN` | Secret Hugging Face API token | `your_hugging_face_token_here` |
| `HF_EMBEDDING_MODEL` | Embedding model identifier | `sentence-transformers/all-MiniLM-L6-v2` |
| `HF_LLM_MODEL` | Answer-generation model identifier | `openai/gpt-oss-120b:fastest` |
| `HF_JUDGE_MODEL` | Required only by offline faithfulness evaluation | `Qwen/Qwen3-14B` |
| `HF_JUDGE_PROVIDER` | Required pinned provider for offline judging | `nscale` |
| `HF_RERANKER_MODEL` | Local cross-encoder model identifier | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| `RERANKER_CANDIDATE_K` | Hybrid candidates sent to the reranker | `20` |
| `RERANKER_FINAL_K` | Default chunks returned after reranking | `3` |
| `ALLOWED_ORIGINS` | Comma-separated frontend origins permitted by CORS | `http://localhost:5173,http://127.0.0.1:5173` |

### Frontend (`frontend/.env`)

| Variable | Purpose | Local example |
|---|---|---|
| `VITE_BACKEND_URL` | Public base URL of the FastAPI backend | `http://127.0.0.1:8000` |

Only variables prefixed with `VITE_` are exposed to frontend code. Never place `HF_TOKEN` or another secret in the frontend environment.

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check whether the backend is running |
| `POST` | `/documents/upload` | Upload and process a PDF using form-data key `file` |
| `GET` | `/documents/vector-db/stats` | Get the collection name, vector count, and database path |
| `POST` | `/embeddings/preview` | Preview an embedding response |
| `POST` | `/chat/retrieve-preview` | Retrieve relevant chunks without generating an answer |
| `POST` | `/chat/ask` | Retrieve context and generate a grounded answer |
| `POST` | `/evaluation/retrieval` | Evaluate retrieval results |
| `POST` | `/evaluation/answer` | Evaluate a generated answer |

Refer to `/docs` for the current request and response schemas.
Chat and evaluation request bodies must include the `document_id` returned by
`POST /documents/upload`.
The chat answer response includes `citation_validation` diagnostics. A valid
safe abstention may have no cited tags because it makes no factual claim.
Chat and answer-evaluation responses also include a fully qualified
`prompt_version`, such as `answer.v1`.

## Prompt versions

Prompt families live in `backend/config/prompts.yaml`. To change an answer
prompt, copy the current entry to a new version such as `v2`, edit that copy,
and set the answer family's `active_version` to `v2`; keep `v1` for rollback
and comparison. The backend validates every version at startup and caches the
registry, so restart the backend after any prompt-file change.

## Golden evaluation corpus

`eval/golden_dataset.jsonl` contains 150 cases across three fully fictional,
license-safe PDFs: an expedition report, an API reference, and an annual report.
Each PDF has 30 factual, 10 synthesis, and 10 unanswerable questions. Answerable
records identify every required 1-indexed `source_pages` value; unanswerable
records use an empty page list. See `eval/README.md` for the complete schema and
corpus design.

Validate fixture references and dataset invariants from `backend/` with:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_golden_dataset.py" -v
```

## Offline faithfulness evaluation

The evaluator runs the real upload and chat routes in-process, so no separate
Uvicorn server is needed. It still calls Hugging Face for embeddings, answers,
and judging; "offline" means batch evaluation outside the web UI, not network-free.
Set `HF_JUDGE_MODEL=Qwen/Qwen3-14B` and `HF_JUDGE_PROVIDER=nscale` in
`backend/.env`, then start with one case from the project root:

```powershell
.\backend\venv\Scripts\python.exe .\eval\run_eval.py --limit 1
```

Useful filters can be combined:

```powershell
.\backend\venv\Scripts\python.exe .\eval\run_eval.py --fixture pdf2_api_reference --category synthesis --limit 3
.\backend\venv\Scripts\python.exe .\eval\run_eval.py
```

Timestamped summaries and per-question JSONL files are written to
`eval/results/`. Each completed row is flushed immediately; a provider failure
leaves a `.partial.json` summary and stops without discarding earlier cases.
A strict `response_format` JSON Schema requires `score`, `verdict`, and `reason`.
Verdicts are `supported`, `partially_supported`, or `unsupported`; only the first
counts toward `faithfulness_pass_rate`. Invalid raw message content is logged in
escaped form, then retried exactly once. A provider that rejects structured
output fails immediately with a capability error instead of falling back to
unconstrained prose.
The provider schema enforces structure, required fields, basic types, and the
verdict enum. Local validation enforces the exact field set, score range, and
non-empty reason because some provider grammar compilers reject those constraints.
Before uploading fixtures, the runner requires live router metadata to report
structured-output support for the exact model/provider and makes one
schema-conformance judge call. This preflight never retries; normal evaluation
still retries exactly once only after receiving malformed or locally invalid
judge content.

`Qwen/Qwen3-14B` on `nscale` starts a clean evaluation series. The earlier
Qwen2.5/Together and Qwen2.5/Featherless attempts did not complete a representative
run, so there is no defensible paired calibration baseline. Do not treat scores
across that judge cutover as directly comparable; establish the initial baseline
with the first completed 150-case Qwen3/nscale run.
A full run performs roughly 150 answer calls and 150 judge calls, in addition to
embedding and reranking. Because fixtures use the real upload route, local
ignored upload/Chroma data grows with each run; CI uses a fresh workspace.

## Pull-request quality gate

Add `HF_TOKEN` under **Repository settings > Secrets and variables > Actions** as
an encrypted repository secret. Do not commit the token or define it as a plain
workflow variable. The judge model is the non-secret workflow value
`HF_JUDGE_MODEL=Qwen/Qwen3-14B`.

Trusted pull requests evaluate a deterministic, balanced 18-case sample: two
cases from every fixture/category combination. CI requires a completed run, zero
provider/parsing/evaluation errors, and mean faithfulness of at least `0.80`.
This threshold is provisional because no full Phase 6 baseline exists yet; after
the first successful 150-case run, review it against the measured mean and score
distribution before treating it as stable.

Run all 150 cases from **Actions > RAG quality gate > Run workflow**. Every
trusted run uploads summaries and per-question JSONL under a
`rag-evaluation-<run-id>` artifact, even on failure. Forked pull requests never
receive `HF_TOKEN`; they still run mocked backend tests and the frontend build,
then clearly report that live evaluation was skipped. Keep this workflow on
`pull_request`, not `pull_request_target`, to protect the fork trust boundary.

After the workflow has run once, add a branch ruleset for the protected branch
and require both `Unit tests and frontend build` and `Trusted RAG evaluation`.
The first check protects every PR from ordinary test/build failures; the second
enforces live quality on trusted PRs and reports success when its job is
conditionally skipped for a fork.

## Running locally

Keep both processes running at the same time:

```text
Terminal 1: cd backend  ->  uvicorn app.main:app --reload
Terminal 2: cd frontend ->  npm run dev
```

Then open `http://localhost:5173`.

## Deployment

### Render backend

Create a Render **Web Service** from this repository with:

| Setting | Value |
|---|---|
| Root Directory | `backend` |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |

Configure these Render environment variables:

```text
HF_TOKEN=your-secret-token
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
HF_LLM_MODEL=openai/gpt-oss-120b:fastest
HF_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2
RERANKER_CANDIDATE_K=20
RERANKER_FINAL_K=3
ALLOWED_ORIGINS=https://your-vercel-frontend.vercel.app
PYTHON_VERSION=3.11.9
```

Do not include a trailing slash in `ALLOWED_ORIGINS`. For multiple permitted frontends, separate origins with commas.

This project currently stores uploaded PDFs and ChromaDB data on the local filesystem. Free deployment instances commonly use ephemeral filesystems, so this data may reset after a restart or redeployment. Use a Render persistent disk or migrate files and vectors to managed persistent services for durable production storage.

### Vercel frontend

Import the same repository into Vercel with:

| Setting | Value |
|---|---|
| Framework Preset | Vite |
| Root Directory | `frontend` |
| Build Command | `npm run build` |
| Output Directory | `dist` |

Configure this Vercel environment variable:

```text
VITE_BACKEND_URL=https://your-render-backend-url.onrender.com
```

Redeploy the frontend after changing a Vite environment variable because its value is included at build time.

## CORS configuration

Browsers block frontend requests to a different origin unless the backend explicitly permits that origin. The backend reads `ALLOWED_ORIGINS` as a comma-separated environment value and passes the resulting list to FastAPI's CORS middleware.

For local development:

```text
ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

For deployment:

```text
ALLOWED_ORIGINS=https://your-project.vercel.app
```

Do not use a wildcard origin together with credential support. CORS controls browser access but is not authentication or authorization.

## Limitations

- All uploaded documents share one ChromaDB collection, with retrieval filtered
  by the selected document ID.
- The app has no authentication, authorization, rate limiting, or upload-size limit.
- Re-uploading the same PDF creates another set of vectors.
- Local PDF and ChromaDB storage requires a persistent disk in deployment.
- Answer quality depends on PDF text quality, chunking, retrieval, and model availability.
- Local reranking adds memory use and first-query model-download latency; failures
  fall back to the hybrid rank rather than failing chat.
- Citation enforcement checks that claims contain valid returned source tags; it
  does not yet prove that the cited passage semantically supports each claim.
- Prompt changes require a backend restart because validated prompts are cached.
- Scanned PDFs require OCR, which is not currently included.

## Future improvements

- Filter retrieval by `document_id`, session, or authenticated user
- Add document listing, selection, and deletion
- Add duplicate-document detection
- Add authentication and per-user storage isolation
- Add file-size limits, rate limiting, and background processing
- Use managed object storage and a hosted vector database
- Add OCR for scanned PDFs
- Stream generated answers to the frontend
- Add automated backend and frontend tests
- Add chat history and richer evaluation reporting

## CI workflow test.

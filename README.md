# Hybrid RAG Workspace

A local-first document question-answering application. Upload a supported document, ask questions grounded in its contents, extract questions already present, generate practice questions, or create a cited summary. Retrieval combines dense and BM25 search with reciprocal rank fusion, cross-encoder reranking, and MMR passage selection. Answers include source evidence and structural and semantic citation checks.

## Architecture

```mermaid
flowchart LR
  U[Next.js workspace] --> A[FastAPI]
  A --> I[Loader and recursive chunker]
  I --> E[MiniLM embeddings]
  E --> Q[(Qdrant: dense plus BM25)]
  A --> R[Multi-query retrieval]
  R --> Q
  R --> F[Multi-list RRF]
  F --> X[Cross-encoder reranker]
  X --> M[MMR selection]
  M --> C[Context and citations]
  C --> G[Groq answer generation]
  G --> V[Structural and semantic checks]
  V --> U
  C --> S[Map-reduce summaries]
  S --> G
```

## Stack and requirements

- Python 3.11–3.13, FastAPI, Uvicorn, Pydantic
- Qdrant (Docker locally or Qdrant Cloud)
- `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Supported uploads: PDF, DOCX, PPTX, XLSX, TXT, Markdown, CSV, HTML, RTF, and JSON
- Groq API credentials and a model enabled for the account
- Node.js 20+ and npm for the Next.js frontend
- Docker Desktop for containerized Qdrant/deployment

The first run downloads embedding and reranker model weights. A Groq API key is required for multi-query expansion, answer generation, semantic citation verification, and summaries.

## Setup

From the project directory, make a local environment file:

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. Never commit that file or private uploads. Adjust `QDRANT_URL`, and `QDRANT_API_KEY` for Qdrant Cloud.

### Start Qdrant with Docker

```powershell
docker compose up -d qdrant
```

The named `qdrant_data` volume persists collection data. The application creates the configured collection and text index only when needed; it does not drop or recreate an existing collection.

### Start the backend

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn api.main:app --reload
```

API docs are at <http://localhost:8000/docs>. Health is available at <http://localhost:8000/health>.

### Start the frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000>. Set `NEXT_PUBLIC_API_URL` before building if the API is hosted elsewhere. The frontend includes upload, document list/delete, document-scoped chat with citations, optional retrieval details, and summary generation.

### Run the complete local stack

After creating `.env` and adding the Groq key:

```powershell
.\start-stack.ps1
```

This starts persistent Qdrant, FastAPI, and Next.js on ports 6333, 8000, and 3000.

The launcher creates `.env` from `.env.example` only when `.env` is missing, then builds and starts the three services. Add `GROQ_API_KEY` before using chat or summaries. `.\check-stack.ps1` checks the published endpoints. `.\stop-stack.ps1` stops the containers and preserves all named volumes. To target Qdrant Cloud, set `COMPOSE_QDRANT_URL` to the cloud endpoint and `QDRANT_API_KEY` to its key; set `CORS_ORIGINS` and `NEXT_PUBLIC_API_URL` to the deployed frontend and backend origins before building.

## Upload and chat

Use the dashboard to upload a PDF, Word document, PowerPoint presentation, Excel workbook, TXT, Markdown, CSV, HTML, RTF, or JSON file. Files are limited by `MAX_FILE_SIZE` (20 MiB by default), saved under `data/documents/uploads`, assigned a generated UUID, chunked, embedded, and indexed. The API returns the UUID and chunk count. Select a document and then ask a question, request extraction of its existing questions, or ask for new practice questions based on it. The model is prompted to use retrieved document evidence, cite sources, and say when evidence is insufficient. Generated answers still require human review. Select a document before asking questions to scope every dense and BM25 list to that UUID. Leaving `document_id` out of a direct `/chat` API request explicitly requests collection-wide search.

PDF text extraction uses `pypdf`; scanned/image-only PDFs need OCR, which is not currently included. Word, PowerPoint, and Excel uploads use their standard Office formats (`.docx`, `.pptx`, `.xlsx`); old binary Office files such as `.doc`, `.ppt`, and `.xls` are not supported. Page citations are available for PDFs and slide citations for PowerPoint. Other formats are indexed with filename citations.

The current service is single-tenant. UUID filtering keeps document-scoped queries isolated, but UUIDs are not an authorization mechanism; deploy behind authentication and tenant-aware access controls before exposing it to multiple users.

Summaries use batched map-reduce and checkpoint partial results in `data/summaries`. Completed summaries are cached by document UUID. Checkpoint and cache files are local to the backend volume.

## API

All responses are JSON. Heavy chat, indexing, and summarization operations are run outside the ASGI event loop.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service identity and docs link |
| `GET` | `/health` | Readiness status |
| `POST` | `/upload` | Multipart field `file`; accepts the supported formats listed above and returns `document_id`, filename, and chunk count |
| `POST` | `/chat` | JSON `{ "question": "...", "document_id": "<uuid>" }`; omit ID for collection-wide retrieval |
| `POST` | `/summarize/{document_id}` | Generate or return cached document summary |
| `GET` | `/summarize/{document_id}/status` | Read in-memory map/reduce progress while summarizing |
| `GET` | `/documents` | List indexed document UUIDs and chunk counts |
| `GET` | `/documents/{document_id}` | Get document inventory entry |
| `DELETE` | `/documents/{document_id}` | Delete matching indexed points, uploaded file, and local summaries |

Chat responses include `question`, `answer`, `document_id`, `sources`, `citation_validation`, `semantic_validation`, and `retrieval_metadata`. A malformed UUID is 400; an unknown selected document is 404. API errors do not expose tracebacks or provider responses.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | required | Groq secret |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model name |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint |
| `QDRANT_API_KEY` | empty | Optional Qdrant Cloud key |
| `QDRANT_COLLECTION` | `hybrid_rag` | Collection name |
| `DENSE_VECTOR_SIZE` | `384` | Dense vector size for newly created collections |
| `EMBEDDING_MODEL` | MiniLM L6 v2 | Sentence embedding model |
| `RERANKER_MODEL` | MS MARCO MiniLM L6 v2 | Cross-encoder model |
| `MAX_FILE_SIZE` | `20971520` | Upload byte cap |
| `MAX_CONTEXT_CHARS` | `6000` | Maximum answer context characters |
| `RETRIEVAL_LIMIT` | `30` | Candidates per query per retriever |
| `FINAL_LIMIT` | `10` | MMR-selected chunks |
| `RRF_K` / `MMR_LAMBDA` | `60` / `0.7` | Fusion rank constant and MMR relevance/diversity weight |
| `SUMMARY_BATCH_SIZE` | `20` | Chunks per map batch |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated allowed origins |
| `UPLOAD_DIR` / `SUMMARY_DIR` | under `data/` | Local file storage |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | Word chunking parameters |
| `UPSERT_BATCH_SIZE` | `64` | Bounded embedding/Qdrant insertion batch size |

## Retrieval and citation behavior

Each generated query makes one dense and one BM25 search, preserving their independent rankings. RRF uses `1 / (k + rank)` per list and stable `(document_id, chunk_id)` keys. The cross-encoder scores query/chunk pairs; the highest raw score across generated queries ranks each chunk. These scores are ranking values, not probabilities. MMR min-max normalizes the candidate scores for the relevance term and subtracts cosine redundancy from chunk embeddings.

Structural citation validation checks IDs against returned sources and reports invalid, unused, and uncited lines. Semantic verification separately asks the configured LLM to evaluate claim support against source text. Provider/parsing failures return a non-success status rather than crashing chat. Semantic verification is an LLM check, not a formal proof.

## Tests and evaluation

Run unit and API tests with:

```powershell
python -m pytest -q
```

The tests use fakes for Qdrant and Groq where appropriate. Live Qdrant and Groq connection/integration checks require those services and credentials. Evaluation helpers report retrieval metrics only when supplied real relevance judgments; this project does not include a labeled benchmark or claim quality scores.

## Deployment

The backend and frontend have Dockerfiles; `docker-compose.yml` provides a local persistent Qdrant volume plus application file volumes. In production:

1. Use Qdrant Cloud or a protected persistent Qdrant cluster and store its URL/key in a secret manager.
2. Set `CORS_ORIGINS` to the exact frontend origin and set the frontend API URL at build time.
3. Put FastAPI and Next.js behind TLS termination and authentication. Add tenant-level authorization before multi-user use.
4. Persist and back up Qdrant plus upload/summary storage with access controls; protect uploaded content as private data.
5. Pin container images and Python/npm dependency versions through reviewed lockfiles for production releases.

For a single Linux VM, install Docker Engine and the Compose plugin, copy the project, configure `.env`, and run `docker compose up --build -d`. Put a TLS reverse proxy in front of ports 3000 and 8000, restrict Qdrant to a private network, and point `CORS_ORIGINS` at the public frontend origin. The compose file is a single-host deployment template; it does not configure authentication, TLS, backups, or high availability.

Do not expose Qdrant's ports publicly without access controls. No deployment is performed by this repository setup.

## Troubleshooting

- `503`/degraded health: check Qdrant reachability, `GROQ_API_KEY`, model downloads, and backend logs.
- Upload reports no text: the PDF may be image-only; OCR is not currently implemented. For Office files, use `.docx`, `.pptx`, or `.xlsx` rather than older `.doc`, `.ppt`, or `.xls` files.
- Missing answers: ensure a document is indexed, confirm the selected UUID, and inspect returned retrieval details.
- Qdrant collection mismatch: verify collection name and vector dimensions. Existing collections are preserved; do not delete data to resolve configuration errors.
- Groq rate limits/provider outages: retry after service recovery; semantic verification reports unavailable separately.

## Current limitations

- No OCR, authentication/authorization, durable upload job queue, or multi-user document isolation.
- Summary progress is represented by the request's loading state and local checkpoint files; there is no persistent progress endpoint.
- The dashboard retrieval panel shows query/count metadata but not raw per-stage chunk payloads.
- Integration acceptance requires a reachable Qdrant instance, a valid Groq key, downloaded model artifacts, and a running browser frontend.

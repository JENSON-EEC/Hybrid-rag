# Hybrid RAG Technical Audit

Scope: source files, configuration, tests, ingestion, retrieval, generation, and API in the supplied repository. The original project at `C:\Users\jenso\hybrid-rag` was inspected read-only. Its `.env`, uploads, Qdrant storage, and virtual environment were not copied.

## Working or substantially implemented

- PDF, DOCX, and TXT extraction and recursive word-based chunking exist.
- Dense and Qdrant full-text BM25 searches each accept a `document_id` filter.
- Multi-query retrieval preserves separate dense/BM25 result lists; RRF and cross-encoder reranking are implemented.
- MMR uses normalized cross-encoder ranking scores and cosine similarity of chunk embeddings.
- Context includes source/page and citation IDs; a citation structure checker and LLM-based semantic verifier exist.
- Map/reduce summaries and per-batch checkpoint writes exist.
- Upload endpoint validates extension and a 20 MB cap before indexing.

## Broken or incomplete

- `RAGPipeline.ask()` returns a dictionary, but `/chat` treats it as a string, and the response model discards citations, verification, and retrieval metadata.
- Root `test_rag.py` combines reusable application code with a hardcoded document ID and interactive test loop.
- `/chat` accepts malformed or unknown IDs without a clear 400/404 contract; absence silently searches the whole collection.
- No document list/detail/delete endpoints, upload metadata/status, or API-level tests exist.
- PDF empty text and corrupt files are not consistently distinguished. TXT decoding errors and empty DOCX/PDF documents need clean validation.
- Indexing lacks duplicate-safe upsert IDs, document inventory metadata, and cleanup on partial failure.
- The semantic verifier can throw on provider/parse failures; empty context does not explicitly produce a failed validation result.
- Citation validity does not fail for missing source evidence or uncited factual text.
- Summary cache has no robust schema validation, retries are limited to rate limits, and no progress endpoint exists.
- Most behavior is hidden in noisy `print` calls; retrieval score details are not returned.
- Configuration is hardcoded to local Qdrant and model defaults; `.env.example` is absent and requirements omit most direct runtime dependencies.

## Missing

- Next.js frontend, automated pytest suite, API schemas for source/verification output, deployment Dockerfiles/compose, operational README, progress/status persistence, and substantive evaluation metrics.
- User/authentication isolation. The current application is single-tenant; document IDs are not an authorization boundary.

## Architecture, security, and performance concerns

- FastAPI upload indexing and summarization are synchronous CPU/network work; running them on the event loop would block concurrent requests.
- Document file name is sanitized to a basename, but upload bytes are first read into memory. It is bounded, though streaming to a temp file is preferable.
- CORS policy and request-rate limits are not configured. Error details are mostly generic, which is good, but semantic verification currently returns raw provider output on malformed JSON.
- A selected-document filter is applied consistently in the retrieval layers. Global retrieval when `document_id` is omitted is useful but must be explicit in API semantics; selected-document mode must check existence and never fall back globally.
- RRF keys chunks using source/page/text rather than stable chunk/document identifiers, risking collision between documents with identical names/content. Cross-encoder output is a relevance score, not a probability. MMR min-max normalizes these scores only for within-query diversity selection; equal scores are all treated equally.
- Summary checkpoints are local files and have no locking, so simultaneous summary requests can race.

## Recommended implementation order

1. Repair RAG/API response contract and document-ID validation/isolation.
2. Add Qdrant inventory/deletion helpers, robust ingestion, settings, and health checks.
3. Add deterministic unit/API tests with external services mocked.
4. Add frontend, docs, and deployment configuration.
5. Run local checks; report any integrations that require Qdrant or Groq credentials.

## Resolved in this working copy

- The FastAPI chat route now preserves the structured RAG response, validates UUIDs, returns sources/verifications/metadata, and returns 404 for an unknown selected document. Omitted IDs mean collection-wide search.
- Dense and BM25 searches receive the same selected UUID. RRF keys use document and globally unique chunk IDs; chunk IDs no longer restart on each PDF page.
- Indexing rejects reused UUIDs, embeds/upserts bounded batches, and cleans up only points created in a failed attempt.
- API inventory, detail, delete, summary progress, and summary checkpoint routes are implemented. Selected-document and collection filters remain explicit.
- Empty/invalid citations, malformed semantic-verifier output, and provider failures now return clear non-success states without printing document content into server logs.
- Settings, `.env.example`, persistent Docker volumes, deployment files, README, ranking metrics, and a focused unit/API suite are included.
- The old `reindex_sample.py` no longer deletes records; it safely indexes with a new generated UUID.
- The frontend scaffold is implemented, but a Next.js build could not be run because the npm registry was unreachable in this environment.
- `start-stack.ps1`, `check-stack.ps1`, and `stop-stack.ps1` now provide a guarded local Compose workflow; `stop-stack.ps1` keeps named data volumes intact. Compose supports environment-based Qdrant URL, image, and CORS configuration.

"""FastAPI surface for document ingestion and document-grounded RAG."""
from __future__ import annotations

import logging
import time
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from qdrant_client import models

from config.settings import settings
from database.insert_documents import DocumentIndexer
from database.qdrant_db import QdrantDatabase
from generation.document_chunks import DocumentChunkRetriever
from generation.document_summarizer import MapReduceSummarizer
from test_rag import RAGPipeline

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # None explicitly means collection-wide search; a UUID scopes every retrieval list.
    document_id: str | None = None

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class ChatResponse(BaseModel):
    question: str
    intent: str = "answer"
    answer: str
    document_id: str | None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    citation_validation: dict[str, Any]
    semantic_validation: dict[str, Any]
    retrieval_metadata: dict[str, Any] = Field(default_factory=dict)


class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    chunks_count: int
    status: str = "indexed"


class SummaryResponse(BaseModel):
    document_id: str
    summary: str
    cached: bool = False


def _chunks(document_id: str):
    return DocumentChunkRetriever().get_all_chunks(document_id)


def _document_exists(document_id: str) -> bool:
    retriever = DocumentChunkRetriever()
    points, _ = retriever.client.scroll(
        collection_name=retriever.collection_name,
        scroll_filter=models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
        ]),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return bool(points)


def _document_inventory() -> dict[str, dict[str, Any]]:
    retriever = DocumentChunkRetriever()
    docs: dict[str, dict[str, Any]] = {}
    offset = None
    while True:
        points, offset = retriever.client.scroll(
            collection_name=retriever.collection_name, limit=256, offset=offset,
            with_payload=["document_id", "source"], with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("document_id")
            if not doc_id:
                continue
            entry = docs.setdefault(doc_id, {
                "document_id": doc_id, "filename": payload.get("source", "Unknown"),
                "chunks_count": 0, "status": "indexed",
            })
            entry["chunks_count"] += 1
        if offset is None:
            break
    for doc_id, entry in docs.items():
        stored_file = next(settings.upload_dir.glob(f"{doc_id}.*"), None)
        entry["file_size_bytes"] = stored_file.stat().st_size if stored_file else None
    return docs


def _validate_document_id(document_id: str | None) -> str | None:
    if document_id is None:
        return None
    try:
        return str(uuid.UUID(document_id))
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=400, detail="document_id must be a valid UUID.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.summary_progress = {}
    app.state.summary_locks = {}
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    try:
        database = QdrantDatabase()
        for attempt in range(6):
            try:
                await run_in_threadpool(database.ensure_collection)
                break
            except Exception:
                if attempt == 5:
                    raise
                delay = min(2 ** attempt, 10)
                logger.warning("Qdrant is not ready; retrying in %ss", delay)
                time.sleep(delay)
        app.state.rag = RAGPipeline()
        app.state.indexer = DocumentIndexer(
            embedder=app.state.rag.retriever.dense_retriever.embedder
        )
        app.state.startup_error = None
    except Exception as exc:
        # Keep health/docs available when an external service or model is unavailable.
        logger.exception("RAG service initialization failed")
        app.state.startup_error = str(exc)
    yield


app = FastAPI(
    title="Hybrid RAG API",
    description="Document ingestion, hybrid retrieval, grounded chat, and summaries.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


def _service(request: Request, name: str):
    service = getattr(request.app.state, name, None)
    if service is None:
        raise HTTPException(status_code=503, detail=f"{name} service is unavailable.")
    return service


@app.get("/")
def home():
    return {"message": "Hybrid RAG API", "status": "success", "docs": "/docs"}


@app.get("/health")
def health(request: Request):
    ready = getattr(request.app.state, "startup_error", None) is None
    groq_configured = settings.groq_configured
    return {
        "status": "healthy" if ready and groq_configured else "degraded",
        "ready": ready,
        "services": {"groq_configured": groq_configured},
    }


@app.post("/upload", response_model=UploadResponse, status_code=201)
async def upload_document(request: Request, file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    extension = Path(filename).suffix.lower()
    if not filename or extension not in settings.allowed_extensions:
        supported = ", ".join(sorted(ext.lstrip(".").upper() for ext in settings.allowed_extensions))
        raise HTTPException(400, f"Unsupported file type. Supported formats: {supported}.")
    try:
        data = await file.read(settings.max_file_size + 1)
        if not data:
            raise HTTPException(400, "Uploaded file is empty.")
        if len(data) > settings.max_file_size:
            raise HTTPException(413, "File size exceeds the configured limit.")
        document_id = str(uuid.uuid4())
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = settings.upload_dir / f"{document_id}{extension}"
        stored_path.write_bytes(data)
        try:
            indexer = _service(request, "indexer")
            result = await run_in_threadpool(
                indexer.index_document, str(stored_path), document_id, filename
            )
        except Exception:
            stored_path.unlink(missing_ok=True)
            raise
        return UploadResponse(
            message="Document uploaded and indexed successfully.",
            document_id=result["document_id"], filename=filename,
            chunks_count=result["chunks_count"],
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.exception("Document upload/indexing failed")
        raise HTTPException(500, "Failed to upload and index document.") from exc
    finally:
        await file.close()


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request):
    document_id = _validate_document_id(body.document_id)
    if document_id is not None and not await run_in_threadpool(_document_exists, document_id):
        raise HTTPException(404, "Document not found or has no indexed content.")
    rag = _service(request, "rag")
    try:
        result = await run_in_threadpool(rag.ask, body.question.strip(), document_id)
        if not isinstance(result, dict):
            raise TypeError("RAG pipeline returned an invalid response")
        return ChatResponse(
            question=body.question.strip(), answer=result.get("answer", ""),
            intent=result.get("intent", "answer"),
            document_id=document_id, sources=result.get("sources", []),
            citation_validation=result.get("citation_validation", {}),
            semantic_validation=result.get("semantic_validation", {}),
            retrieval_metadata=result.get("retrieval_metadata", {}),
        )
    except HTTPException:
        raise
    except RuntimeError as exc:
        if "GROQ_API_KEY" in str(exc):
            raise HTTPException(503, "Answer generation is unavailable; configure GROQ_API_KEY.") from exc
        logger.exception("Chat request failed")
        raise HTTPException(500, "Failed to process your question.") from exc
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(500, "Failed to process your question.") from exc


@app.get("/documents")
async def list_documents():
    try:
        docs = await run_in_threadpool(_document_inventory)
        return {"documents": list(docs.values()), "total": len(docs)}
    except Exception as exc:
        logger.exception("Could not list documents")
        raise HTTPException(503, "Document store is unavailable.") from exc


@app.get("/documents/{document_id}")
async def get_document(document_id: str):
    document_id = _validate_document_id(document_id)
    docs = await run_in_threadpool(_document_inventory)
    if document_id not in docs:
        raise HTTPException(404, "Document not found.")
    return docs[document_id]


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str, request: Request):
    document_id = _validate_document_id(document_id)
    lock = request.app.state.summary_locks.setdefault(document_id, threading.Lock())
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A summary is being generated for this document.")
    try:
        if not await run_in_threadpool(_document_exists, document_id):
            raise HTTPException(404, "Document not found.")
        from qdrant_client import models
        client = DocumentChunkRetriever().client
        await run_in_threadpool(
            client.delete, settings.collection_name,
            points_selector=models.FilterSelector(filter=models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ])), wait=True,
        )
        for path in settings.upload_dir.glob(f"{document_id}.*"):
            path.unlink(missing_ok=True)
        for path in settings.summary_dir.glob(f"{document_id}_*"):
            path.unlink(missing_ok=True)
        return {"document_id": document_id, "deleted": True}
    finally:
        lock.release()


@app.post("/summarize/{document_id}", response_model=SummaryResponse)
async def summarize_document(document_id: str, request: Request):
    document_id = _validate_document_id(document_id)
    lock = request.app.state.summary_locks.setdefault(document_id, threading.Lock())
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "A summary is already being generated for this document.")
    try:
        chunks = await run_in_threadpool(_chunks, document_id)
        if not chunks:
            raise HTTPException(404, "Document not found or has no indexed content.")
        settings.summary_dir.mkdir(parents=True, exist_ok=True)
        final_path = settings.summary_dir / f"{document_id}_final_summary.txt"
        if final_path.exists():
            request.app.state.summary_progress[document_id] = {
                "status": "completed", "stage": "cached", "completed": 1, "total": 1,
            }
            return SummaryResponse(document_id=document_id, summary=final_path.read_text(encoding="utf-8"), cached=True)

        def report(stage, completed, total):
            request.app.state.summary_progress[document_id] = {
                "status": "processing", "stage": stage,
                "completed": completed, "total": total,
            }

        report("starting", 0, 1)
        summarizer = MapReduceSummarizer(batch_size=settings.summary_batch_size)
        partial_path = settings.summary_dir / f"{document_id}_partial_summaries.json"
        partials = await run_in_threadpool(summarizer.map_document, chunks, partial_path, report)
        reduce_checkpoint = settings.summary_dir / f"{document_id}_reduce_checkpoint.json"
        summary = await run_in_threadpool(
            summarizer.reduce_summaries, partials, 5, reduce_checkpoint, report
        )
        temp_path = final_path.with_suffix(".tmp")
        temp_path.write_text(summary, encoding="utf-8")
        temp_path.replace(final_path)
        report("completed", 1, 1)
        return SummaryResponse(document_id=document_id, summary=summary)
    except HTTPException:
        raise
    except Exception as exc:
        request.app.state.summary_progress[document_id] = {
            "status": "failed", "stage": "error", "completed": 0, "total": 0,
            "error": "Summarization stopped. Check the backend logs; retrying resumes from saved batches.",
        }
        logger.exception("Document summarization failed")
        raise HTTPException(502, "Document summarization failed.") from exc
    finally:
        lock.release()


@app.get("/summarize/{document_id}/status")
async def summary_status(document_id: str, request: Request):
    document_id = _validate_document_id(document_id)
    return request.app.state.summary_progress.get(document_id, {
        "status": "not_started", "stage": None, "completed": 0, "total": 0,
    })

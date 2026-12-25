"""Environment driven settings; secrets are read but never logged."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


def _csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None = os.getenv("GROQ_API_KEY") or None
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str | None = os.getenv("QDRANT_API_KEY") or None
    collection_name: str = os.getenv("QDRANT_COLLECTION", "hybrid_rag")
    dense_vector_size: int = int(os.getenv("DENSE_VECTOR_SIZE", "384"))
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    max_file_size: int = int(os.getenv("MAX_FILE_SIZE", str(20 * 1024 * 1024)))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "6000"))
    retrieval_limit: int = int(os.getenv("RETRIEVAL_LIMIT", "30"))
    final_limit: int = int(os.getenv("FINAL_LIMIT", "10"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    mmr_lambda: float = float(os.getenv("MMR_LAMBDA", "0.7"))
    summary_batch_size: int = int(os.getenv("SUMMARY_BATCH_SIZE", "20"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    upsert_batch_size: int = int(os.getenv("UPSERT_BATCH_SIZE", "64"))
    cors_origins: tuple[str, ...] = _csv(
        os.getenv("CORS_ORIGINS", "http://localhost:3000")
    )
    upload_dir: Path = Path(os.getenv(
        "UPLOAD_DIR", str(BASE_DIR / "data" / "documents" / "uploads")
    ))
    summary_dir: Path = Path(os.getenv(
        "SUMMARY_DIR", str(BASE_DIR / "data" / "summaries")
    ))
    allowed_extensions: frozenset[str] = frozenset({
        ".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".csv",
        ".html", ".htm", ".rtf", ".json",
    })

    def __post_init__(self):
        for key in ("max_file_size", "max_context_chars", "retrieval_limit",
                    "final_limit", "summary_batch_size", "chunk_size",
                    "upsert_batch_size", "dense_vector_size", "rrf_k"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key.upper()} must be greater than zero")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE")
        if not 0 <= self.mmr_lambda <= 1:
            raise ValueError("MMR_LAMBDA must be between zero and one")

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key)


settings = Settings()

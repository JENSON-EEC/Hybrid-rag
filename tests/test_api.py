from fastapi.testclient import TestClient
from dataclasses import replace
import uuid
from types import SimpleNamespace

from api import main as api


class FakeRag:
    def __init__(self):
        self.calls = []
        self.retriever = SimpleNamespace(dense_retriever=SimpleNamespace(embedder=object()))
    def ask(self, query, document_id=None):
        self.calls.append((query, document_id))
        return {
            "question": query, "answer": "Supported [S1].",
            "sources": [{"citation_id": "S1", "source": "file.txt", "page": 1}],
            "citation_validation": {"citation_valid": True},
            "semantic_validation": {"verification_status": "COMPLETED"},
            "retrieval_metadata": {"candidate_count": 2},
        }


def client(monkeypatch):
    monkeypatch.setattr(api, "QdrantDatabase", lambda: type("Database", (), {"ensure_collection": lambda self: None})())
    monkeypatch.setattr(api, "RAGPipeline", FakeRag)
    monkeypatch.setattr(api, "DocumentIndexer", lambda **kwargs: object())
    monkeypatch.setattr(api, "_document_exists", lambda _doc: True)
    return TestClient(api.app)


def test_chat_returns_sources_verification_and_metadata(monkeypatch):
    doc_id = "b6fc6d74-b9fc-41c4-817b-0d379cfaa931"
    with client(monkeypatch) as c:
        response = c.post("/chat", json={"question": "What happened?", "document_id": doc_id})
        assert response.status_code == 200
        data = response.json()
        assert data["document_id"] == doc_id
        assert data["sources"][0]["citation_id"] == "S1"
        assert data["semantic_validation"]["verification_status"] == "COMPLETED"
        assert data["retrieval_metadata"]["candidate_count"] == 2
        assert c.app.state.rag.calls == [("What happened?", doc_id)]


def test_chat_invalid_id_returns_400_and_unknown_returns_404(monkeypatch):
    with client(monkeypatch) as c:
        assert c.post("/chat", json={"question": "Q", "document_id": "bad"}).status_code == 400
        monkeypatch.setattr(api, "_document_exists", lambda _doc: False)
        assert c.post("/chat", json={
            "question": "Q", "document_id": "b6fc6d74-b9fc-41c4-817b-0d379cfaa931"
        }).status_code == 404


def test_missing_id_is_explicit_collection_wide_mode(monkeypatch):
    with client(monkeypatch) as c:
        response = c.post("/chat", json={"question": "Q"})
        assert response.status_code == 200
        assert response.json()["document_id"] is None
        assert c.app.state.rag.calls == [("Q", None)]


def test_summary_progress_endpoint_starts_with_a_neutral_status(monkeypatch):
    with client(monkeypatch) as c:
        response = c.get("/summarize/b6fc6d74-b9fc-41c4-817b-0d379cfaa931/status")
        assert response.status_code == 200
        assert response.json()["status"] == "not_started"


def test_upload_returns_generated_uuid_and_indexes_saved_file(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "settings", replace(api.settings, upload_dir=tmp_path))
    indexed = {}
    class FakeIndexer:
        def __init__(self, **_kwargs): pass
        def index_document(self, file_path, document_id, source_name):
            indexed.update(path=file_path, document_id=document_id, source_name=source_name)
            return {"document_id": document_id, "chunks_count": 3}
    monkeypatch.setattr(api, "QdrantDatabase", lambda: type("Database", (), {"ensure_collection": lambda self: None})())
    monkeypatch.setattr(api, "RAGPipeline", FakeRag)
    monkeypatch.setattr(api, "DocumentIndexer", FakeIndexer)
    with TestClient(api.app) as c:
        response = c.post("/upload", files={"file": ("notes.txt", b"small document", "text/plain")})
        assert response.status_code == 201
        data = response.json()
        assert uuid.UUID(data["document_id"])
        assert data["chunks_count"] == 3
        assert indexed["document_id"] == data["document_id"]
        assert indexed["source_name"] == "notes.txt"
        assert open(indexed["path"], "rb").read() == b"small document"

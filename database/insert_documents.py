from pathlib import Path
import uuid
import logging

from qdrant_client import QdrantClient, models

from ingestion.loader import DocumentLoader
from ingestion.chunker import RecursiveChunker
from embeddings.dense import DenseEmbedder
from config.settings import settings

logger = logging.getLogger(__name__)


class DocumentIndexer:

    def __init__(self, embedder=None):

        client_options = {"url": settings.qdrant_url}
        if settings.qdrant_api_key:
            client_options["api_key"] = settings.qdrant_api_key
        self.client = QdrantClient(**client_options)

        self.collection_name = settings.collection_name

        self.loader = DocumentLoader()

        self.chunker = RecursiveChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )

        self.embedder = embedder if embedder else DenseEmbedder()

    def index_document(self, file_path, document_id=None, source_name=None):

        # Generate ID only if one wasn't provided
        document_id = document_id or str(uuid.uuid4())
        try:
            document_uuid = uuid.UUID(str(document_id))
            document_id = str(document_uuid)
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("document_id must be a valid UUID.") from exc

        # Reusing an indexed document UUID is ambiguous and can lead to stale
        # chunks; API uploads always issue a fresh UUID.
        existing, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ]),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        if existing:
            raise ValueError("This document_id is already indexed.")

        source_name = source_name or Path(file_path).name

        # Load document
        documents = self.loader.load(file_path)

        if not documents or not any(d.get("text", "").strip() for d in documents):
            raise ValueError("Document contains no extractable text.")

        print(f"\nLoaded {len(documents)} document sections")

        # Split into chunks
        chunks = self.chunker.split_documents(documents)

        print(f"Generated {len(chunks)} chunks")

        if not chunks:
            raise ValueError("Document contains no extractable text.")

        # Embed and insert bounded batches to keep large uploads within memory.
        batch_size = settings.upsert_batch_size
        if batch_size < 1:
            raise ValueError("UPSERT_BATCH_SIZE must be greater than zero.")
        inserted = 0
        inserted_point_ids = []
        try:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                embeddings = self.embedder.generate_embeddings(
                    [chunk["text"] for chunk in batch]
                )
                points = []
                for chunk, embedding in zip(batch, embeddings):
                    point_id = str(uuid.uuid5(document_uuid, str(chunk["chunk_id"])))
                    inserted_point_ids.append(point_id)
                    points.append(models.PointStruct(
                        id=point_id,
                        vector={"dense": embedding},
                        payload={
                            "document_id": document_id,
                            "text": chunk["text"],
                            "source": source_name,
                            "page": chunk["page"],
                            "chunk_id": chunk["chunk_id"],
                            "chunk_index": chunk["chunk_index"],
                        },
                    ))
                self.client.upsert(collection_name=self.collection_name, points=points)
                inserted += len(points)
        except Exception:
            # Indexing is atomic from the document API's perspective.
            try:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=inserted_point_ids),
                    wait=True,
                )
            except Exception:
                logger.exception("Could not clean up partial indexing for document %s", document_id)
            raise

        print("\nDocuments successfully indexed!")

        print(f"Document ID: {document_id}")

        print(f"Total points inserted: {inserted}")

        return {
            "document_id": document_id,
            "chunks_count": inserted
        }


# Standalone testing
if __name__ == "__main__":

    indexer = DocumentIndexer()

    result = indexer.index_document(
        "data/documents/sample.txt"
    )

    print(result)

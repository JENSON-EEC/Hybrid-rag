from qdrant_client import QdrantClient, models
from config.settings import settings


class DocumentChunkRetriever:

    def __init__(self):

        client_options = {"url": settings.qdrant_url}
        if settings.qdrant_api_key:
            client_options["api_key"] = settings.qdrant_api_key
        self.client = QdrantClient(**client_options)

        self.collection_name = settings.collection_name

    def get_all_chunks(self, document_id):

        all_chunks = []
        offset = None
        batch_size = 256

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(
                        value=document_id
                    )
                )
            ]
        )

        while True:

            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            all_chunks.extend(points)

            if next_offset is None:
                break

            offset = next_offset

        # Restore original document order
        all_chunks.sort(
            key=lambda point: (
                point.payload.get("page") or 0,
                point.payload.get("chunk_id", 0)
            )
        )

        return all_chunks

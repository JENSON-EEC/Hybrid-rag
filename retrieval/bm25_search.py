from qdrant_client import QdrantClient, models

from config.settings import settings


class BM25Retriever:
    def __init__(self):
        client_options = {"url": settings.qdrant_url}
        if settings.qdrant_api_key:
            client_options["api_key"] = settings.qdrant_api_key
        self.client = QdrantClient(**client_options)
        self.collection_name = settings.collection_name

    def search(self, query, limit=5, document_id=None):
        query_filter = None
        if document_id is not None:
            query_filter = models.Filter(must=[
                models.FieldCondition(
                    key="document_id", match=models.MatchValue(value=document_id)
                )
            ])
        return self.client.query_points(
            collection_name=self.collection_name,
            query=models.TextQuery(text=query),
            using="text",
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ).points

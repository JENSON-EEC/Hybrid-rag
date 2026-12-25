from qdrant_client import QdrantClient, models
from config.settings import settings


class QdrantDatabase:

    def __init__(self):

        client_options = {"url": settings.qdrant_url}
        if settings.qdrant_api_key:
            client_options["api_key"] = settings.qdrant_api_key
        self.client = QdrantClient(**client_options)

        self.collection_name = settings.collection_name

    def create_collection(self):

        # Check whether collection already exists
        collections = self.client.get_collections()

        existing = [
            collection.name
            for collection in collections.collections
        ]

        if self.collection_name in existing:
            print("Collection already exists!")
            return

        # Create collection
        self.client.create_collection(

            collection_name=self.collection_name,

            vectors_config={

                "dense": models.VectorParams(
                    size=settings.dense_vector_size,
                    distance=models.Distance.COSINE
                )

            }
        )

        print("Collection created successfully!")

    def create_bm25_index(self):

        info = self.client.get_collection(self.collection_name)
        if "text" in (info.payload_schema or {}):
            return

        # Create BM25 full-text index
        self.client.create_payload_index(

            collection_name=self.collection_name,

            field_name="text",

            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
                scoring=models.TextScoringParams(
                    type=models.TextScoringType.BM25
                )
            )
        )

        print("BM25 index created successfully!")

    def ensure_collection(self):
        names = {item.name for item in self.client.get_collections().collections}
        if self.collection_name not in names:
            self.create_collection()
        self.create_bm25_index()

    def get_collection_info(self):

        info = self.client.get_collection(
            collection_name=self.collection_name
        )

        print("\nCollection information:")
        print(info)


if __name__ == "__main__":

    db = QdrantDatabase()

    db.create_collection()

    db.create_bm25_index()

    db.get_collection_info()

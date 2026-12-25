from qdrant_client import QdrantClient, models

client = QdrantClient(
    url="http://localhost:6333"
)

# Collection name
collection_name = "hybrid_rag_documents"

# Create collection
client.create_collection(
    collection_name=collection_name,

    vectors_config=models.VectorParams(
        size=4,
        distance=models.Distance.COSINE
    )
)

print("Collection created successfully!")

# Display collections
print(client.get_collections())
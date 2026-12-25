from database.qdrant_db import QdrantDatabase
from reranking.reranker import DocumentReranker


# Connect to Qdrant
database = QdrantDatabase()
client = database.client

# Retrieve stored documents
results = client.scroll(
    collection_name=database.collection_name,
    limit=4,
    with_payload=True,
    with_vectors=False
)[0]


# User query
query = "What is supervised learning and how does it work?"


# Initialize reranker
reranker = DocumentReranker()


# Rerank documents
ranked_results = reranker.rerank(
    query,
    results
)

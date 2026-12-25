from retrieval.dense_search import DenseRetriever
from retrieval.bm25_search import BM25Retriever

DOCUMENT_ID = input("Document UUID: ").strip()

QUERY = "How does CNN extract spatial features in an intrusion detection system?"

print("\n========== DENSE RETRIEVAL TEST ==========")

dense = DenseRetriever()

dense_results = dense.search(
    query=QUERY,
    limit=5,
    document_id=DOCUMENT_ID
)

print("Dense results:", len(dense_results))


print("\n========== BM25 RETRIEVAL TEST ==========")

bm25 = BM25Retriever()

bm25_results = bm25.search(
    query=QUERY,
    limit=5,
    document_id=DOCUMENT_ID
)

print("BM25 results:", len(bm25_results))
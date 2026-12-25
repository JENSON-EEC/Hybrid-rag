from retrieval.bm25_search import BM25Retriever

retriever = BM25Retriever()

document_id = input("Document UUID: ").strip()

results = retriever.search(
    query="What are the main categories of information?",
    limit=5,
    document_id=document_id
)

print("\nFILTERED BM25 RESULTS")

for result in results:

    print("Source:", result.payload["source"])
    print("Document ID:", result.payload["document_id"])
    print("-" * 50)
from retrieval.hybrid_search import HybridRetriever

retriever = HybridRetriever()

document_id = input("Document UUID: ").strip()

results = retriever.search(
    query="What are the main categories of information?",
    retrieval_limit=5,
    final_limit=3,
    document_id=document_id
)

print("\n========== FILTER VERIFICATION ==========")

for document, score in results:

    print("Document ID:", document.payload["document_id"])
    print("Source:", document.payload["source"])
    print("Reranking Score:", float(score))
    print("-" * 40)
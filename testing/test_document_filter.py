from retrieval.dense_search import DenseRetriever


retriever = DenseRetriever()

document_id = input("Document UUID: ").strip()

results = retriever.search(
    query="What are the main categories of information?",
    limit=5,
    document_id=document_id
)

print("\nFILTERED RESULTS")

for result in results:

    print("Source:", result.payload["source"])

    print("Document ID:", result.payload["document_id"])

    print("Text:", result.payload["text"])

    print("-" * 50)
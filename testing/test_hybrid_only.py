from retrieval.hybrid_search import HybridRetriever

DOCUMENT_ID = input("Document UUID: ").strip()

QUERY = """
How does the proposed hybrid intrusion detection system
combine CNN, LSTM, and Autoencoder architectures to detect cyberattacks?
"""

retriever = HybridRetriever()

results = retriever.search(
    query=QUERY,
    retrieval_limit=10,
    final_limit=5,
    document_id=DOCUMENT_ID
)

print("\n========== HYBRID RETRIEVAL TEST ==========")
print("Final results:", len(results))

for rank, (document, score) in enumerate(results, start=1):
    print(f"\nRank: {rank}")
    print("Document ID:", document.payload.get("document_id"))
    print("Source:", document.payload.get("source"))
    print("Page:", document.payload.get("page"))
    print("Score:", score)
    print("Text:", document.payload.get("text", "")[:200])
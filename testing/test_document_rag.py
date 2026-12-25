from test_rag import RAGPipeline

rag = RAGPipeline()

document_id = input("Document UUID: ").strip()

answer = rag.ask(
    query="What categories of information are recorded in this document?",
    document_id=document_id
)

print("\nFINAL ANSWER:")
print(answer)
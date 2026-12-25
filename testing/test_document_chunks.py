from generation.document_chunks import DocumentChunkRetriever

retriever = DocumentChunkRetriever()

document_id = input("Document UUID: ").strip()

chunks = retriever.get_all_chunks(document_id)

print("\n========== DOCUMENT RETRIEVAL ==========")

print("Total chunks retrieved:", len(chunks))

if chunks:

    print("First page:", chunks[0].payload.get("page"))
    print("Last page:", chunks[-1].payload.get("page"))

    print("\nFirst chunk metadata:")
    print("Page:", chunks[0].payload.get("page"))
    print("Chunk ID:", chunks[0].payload.get("chunk_id"))

    print("\nLast chunk metadata:")
    print("Page:", chunks[-1].payload.get("page"))
    print("Chunk ID:", chunks[-1].payload.get("chunk_id"))
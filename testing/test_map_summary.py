from generation.document_chunks import DocumentChunkRetriever
from generation.document_summarizer import MapReduceSummarizer


document_id = input("Document UUID: ").strip()

# Retrieve all document chunks
retriever = DocumentChunkRetriever()

chunks = retriever.get_all_chunks(document_id)

print("Total chunks:", len(chunks))

# Initialize summarizer
summarizer = MapReduceSummarizer(batch_size=20)

# Create batches
batches = summarizer.create_batches(chunks)

print("Total batches:", len(batches))

# Test only the first batch
first_summary = summarizer.summarize_batch(
    batches[0],
    batch_number=1
)

print("\n========== PARTIAL SUMMARY ==========")
print(first_summary)
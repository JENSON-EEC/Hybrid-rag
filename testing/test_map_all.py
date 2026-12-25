from pathlib import Path

from generation.document_chunks import DocumentChunkRetriever
from generation.document_summarizer import MapReduceSummarizer


document_id = input("Document UUID: ").strip()

# Retrieve document chunks
retriever = DocumentChunkRetriever()
chunks = retriever.get_all_chunks(document_id)

print("Total chunks:", len(chunks))

# Initialize summarizer
summarizer = MapReduceSummarizer(batch_size=20)

# Checkpoint file
checkpoint_path = Path(
    f"data/summaries/{document_id}_partial_summaries.json"
)

# Generate summaries
partial_summaries = summarizer.map_document(
    chunks,
    checkpoint_path
)

print("\n========== MAP COMPLETED ==========")
print("Total summaries:", len(partial_summaries))
print("Saved:", checkpoint_path)
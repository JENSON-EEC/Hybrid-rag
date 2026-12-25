from ingestion.loader import DocumentLoader
from ingestion.chunker import RecursiveChunker

loader = DocumentLoader()

chunker = RecursiveChunker(
    chunk_size=120,
    chunk_overlap=30
)

documents = loader.load("data/documents/sample.txt")

chunks = chunker.split_documents(documents)

for chunk in chunks:

    print("\nChunk ID:", chunk["chunk_id"])
    print("Text:", repr(chunk["text"]))
    print("Length:", len(chunk["text"]))
from ingestion.loader import DocumentLoader

loader = DocumentLoader()

documents = loader.load("data/documents/sample.txt")

for document in documents:

    print("Source:", document["source"])
    print("Page:", document["page"])
    print("Text:", document["text"])
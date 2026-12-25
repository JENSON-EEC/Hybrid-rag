from database.insert_documents import DocumentIndexer

if __name__ == "__main__":
    # A fresh UUID is generated; this intentionally never removes old points.
    indexer = DocumentIndexer()
    print(indexer.index_document("data/documents/sample.txt"))

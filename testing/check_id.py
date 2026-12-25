import sys
from database.qdrant_db import QdrantDatabase

database = QdrantDatabase()
client = database.client

TARGET_ID = sys.argv[1] if len(sys.argv) > 1 else input("Document UUID: ").strip()

points, _ = client.scroll(
    collection_name=database.collection_name,
    limit=500,
    with_payload=True,
    with_vectors=False
)

for point in points:
    stored_id = point.payload.get("document_id")

    if stored_id and stored_id == TARGET_ID:
        print("Stored ID:", repr(stored_id))
        print("Target ID:", repr(TARGET_ID))
        print("Stored length:", len(stored_id))
        print("Target length:", len(TARGET_ID))
        print("Exact match:", stored_id == TARGET_ID)
        print("Stored characters:", [ord(c) for c in stored_id])
        print("Target characters:", [ord(c) for c in TARGET_ID])
        break

import sys
from collections import Counter
from database.qdrant_db import QdrantDatabase

database = QdrantDatabase()
client = database.client
COLLECTION = database.collection_name
TARGET_ID = sys.argv[1] if len(sys.argv) > 1 else input("Document UUID: ").strip()

offset = None
total_points = 0
target_points = 0
point_ids = []
document_counts = Counter()

print("Scanning Qdrant collection...")

while True:
    points, next_offset = client.scroll(
        collection_name=COLLECTION,
        limit=500,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    for point in points:
        total_points += 1

        doc_id = point.payload.get("document_id")
        document_counts[doc_id] += 1

        if doc_id == TARGET_ID:
            target_points += 1
            point_ids.append(point.id)

    if next_offset is None:
        break

    offset = next_offset

print("\n========== DIAGNOSTIC RESULTS ==========")
print("Total points scanned:", total_points)
print("Target document points:", target_points)
print("Unique document IDs:", len(document_counts))

print("\nDocument ID counts:")
for doc_id, count in document_counts.items():
    print(doc_id, "->", count)

print("\nTarget point IDs collected:", len(point_ids))

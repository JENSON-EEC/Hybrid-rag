from database.qdrant_db import QdrantDatabase

database = QdrantDatabase()
client = database.client

result = client.scroll(
    collection_name=database.collection_name,
    limit=10,
    with_payload=True,
    with_vectors=False
)

points = result[0]

for point in points:

    print("\n----------------------------")

    print("ID:", point.id)

    print("Payload:")
    print(point.payload)

    print("\nVector names:")
    print(point.vector.keys())

    print("\nDense vector dimensions:")
    print(len(point.vector["dense"]))

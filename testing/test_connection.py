from database.qdrant_db import QdrantDatabase

# Connect to local Qdrant
client = QdrantDatabase().client

# Check connection
print("Connected to Qdrant!")

# Display collections
collections = client.get_collections()

print(collections)

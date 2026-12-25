from database.qdrant_db import QdrantDatabase


def connect_qdrant():

    try:

        client = QdrantDatabase().client

        print("Qdrant connected successfully!")

        # Server information
        print("\nServer information:")
        print(client.info())

        # Existing collections
        collections = client.get_collections()

        print("\nExisting collections:")

        for collection in collections.collections:
            print(collection.name)

        return client

    except Exception as e:

        print("Connection failed:", e)


if __name__ == "__main__":

    client = connect_qdrant()

from config.settings import settings


class DenseEmbedder:

    def __init__(self):

        self.model_name = settings.embedding_model
        from sentence_transformers import SentenceTransformer


        self.model = SentenceTransformer(
            self.model_name
        )


    def generate_embedding(self, text):

        embedding = self.model.encode(text)

        return embedding.tolist()

    def generate_embeddings(self, texts):

        embeddings = self.model.encode(texts)

        return embeddings.tolist()


if __name__ == "__main__":

    embedder = DenseEmbedder()

    text = "Machine learning is a subset of artificial intelligence."

    vector = embedder.generate_embedding(text)

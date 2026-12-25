import numpy as np

from dense import DenseEmbedder


def cosine_similarity(vector_a, vector_b):

    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)

    dot_product = np.dot(vector_a, vector_b)

    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)

    similarity = dot_product / (
        magnitude_a * magnitude_b
    )

    return similarity


if __name__ == "__main__":

    embedder = DenseEmbedder()

    sentences = [
        "Machine learning is a subset of AI.",
        "Artificial intelligence includes machine learning.",
        "I like eating pizza."
    ]

    embeddings = embedder.generate_embeddings(sentences)

    for i in range(len(sentences)):

        for j in range(i + 1, len(sentences)):

            score = cosine_similarity(
                embeddings[i],
                embeddings[j]
            )

            print("\nSentence A:", sentences[i])
            print("Sentence B:", sentences[j])
            print("Similarity:", round(float(score), 4))
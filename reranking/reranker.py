from config.settings import settings


class DocumentReranker:
    """Cross-encoder ranker; returned scores are raw relevance scores, not probabilities."""

    def __init__(self):
        from sentence_transformers import CrossEncoder

        self.model_name = settings.reranker_model
        self.model = CrossEncoder(self.model_name)

    def rerank(self, queries, documents):
        if not documents:
            return []
        if isinstance(queries, str):
            queries = [queries]
        pairs = []
        pair_mapping = []
        for document_index, document in enumerate(documents):
            text = (document.payload or {}).get("text", "")
            for query_index, query in enumerate(queries):
                pairs.append((query, text))
                pair_mapping.append((document_index, query_index))

        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        grouped_scores = [[] for _ in documents]
        for mapping, score in zip(pair_mapping, scores):
            document_index, _query_index = mapping
            grouped_scores[document_index].append(float(score))

        # A chunk's strongest matching query determines its rerank score.
        ranked = [
            (document, max(score_list))
            for document, score_list in zip(documents, grouped_scores)
            if score_list
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

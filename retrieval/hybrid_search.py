from retrieval.dense_search import DenseRetriever
from retrieval.bm25_search import BM25Retriever
from retrieval.multi_query import MultiQueryGenerator
from reranking.reranker import DocumentReranker
from config.settings import settings



class HybridRetriever:

    def __init__(self):


        self.dense_retriever = DenseRetriever()
        self.bm25_retriever = BM25Retriever()
        self.multi_query = MultiQueryGenerator()
        self.reranker = DocumentReranker()


    # --------------------------------------------------
    # GENERATE UNIQUE CHUNK IDENTIFIER
    # --------------------------------------------------

    def get_chunk_key(self, result):

        payload = result.payload

        # Stable IDs prevent same-named documents from collapsing together.
        if payload.get("document_id") is not None and payload.get("chunk_id") is not None:
            return payload["document_id"], payload["chunk_id"]
        return str(result.id)

    # --------------------------------------------------
    # RECIPROCAL RANK FUSION
    # --------------------------------------------------

    def reciprocal_rank_fusion(self, result_lists, k=60):

        scores = {}
        documents = {}


        for list_index, results in enumerate(result_lists, start=1):

            # Deduplicate within this individual result list
            unique_results = {}

            for result in results:

                key = self.get_chunk_key(result)

                unique_results.setdefault(key, result)


            # Each list maintains its own ranking
            for rank, (key, result) in enumerate(
                unique_results.items(),
                start=1
            ):

                rrf_score = 1 / (k + rank)

                scores[key] = scores.get(key, 0) + rrf_score

                documents[key] = result

        # Sort by accumulated RRF score
        self.last_rrf_scores = scores
        ranked_documents = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        fused_results = [
            documents[key]
            for key, score in ranked_documents
        ]


        return fused_results

    # --------------------------------------------------
    # MULTI-QUERY HYBRID RETRIEVAL
    # --------------------------------------------------

    def multi_query_retrieval(
        self,
        queries,
        retrieval_limit,
        document_id
    ):

        result_lists = []
        self._retrieval_lists = []

        for index, query in enumerate(queries, start=1):



            # Dense Retrieval

            dense_results = self.dense_retriever.search(
                query,
                limit=retrieval_limit,
                document_id=document_id
            )

            # BM25 Retrieval

            bm25_results = self.bm25_retriever.search(
                query,
                limit=retrieval_limit,
                document_id=document_id
            )

            # Preserve each independent ranking
            result_lists.append(dense_results)
            result_lists.append(bm25_results)
            self._retrieval_lists.extend([
                {"query": query, "retriever": "dense", "results": dense_results},
                {"query": query, "retriever": "bm25", "results": bm25_results},
            ])



        return result_lists

    # --------------------------------------------------
    # MAXIMAL MARGINAL RELEVANCE (MMR)
    # --------------------------------------------------

    def select_mmr(
        self,
        reranked_results,
        top_k=5,
        lambda_mult=0.7
    ):

        import numpy as np

        if not reranked_results:
            self.last_mmr_details = []
            return []


        documents = [
            document
            for document, score in reranked_results
        ]

        relevance_scores = np.array(
            [float(score) for document, score in reranked_results],
            dtype=float
        )

        # ----------------------------------------------
        # STEP 1: Normalize relevance scores
        # ----------------------------------------------

        min_score = relevance_scores.min()
        max_score = relevance_scores.max()

        if max_score == min_score:

            normalized_scores = np.ones_like(relevance_scores)

        else:

            normalized_scores = (
                (relevance_scores - min_score)
                / (max_score - min_score)
            )

        # ----------------------------------------------
        # STEP 2: Generate document embeddings
        # ----------------------------------------------

        texts = [
            document.payload.get("text", "")
            for document in documents
        ]

        embeddings = np.array(
            self.dense_retriever.embedder.generate_embeddings(texts),
            dtype=float
        )

        # Normalize embeddings for cosine similarity
        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True
        )

        embeddings = embeddings / np.maximum(norms, 1e-12)

        # ----------------------------------------------
        # STEP 3: Calculate cosine similarity matrix
        # ----------------------------------------------

        similarity_matrix = embeddings @ embeddings.T

        # Treat negative similarity as zero redundancy
        similarity_matrix = np.clip(
            similarity_matrix,
            0.0,
            1.0
        )

        # ----------------------------------------------
        # STEP 4: Greedy MMR selection
        # ----------------------------------------------

        selected_indices = []
        selection_details = []

        remaining_indices = list(range(len(documents)))

        while remaining_indices and len(selected_indices) < top_k:

            best_index = None
            best_mmr_score = float("-inf")

            for candidate_index in remaining_indices:

                relevance = normalized_scores[candidate_index]

                if selected_indices:

                    redundancy = max(
                        similarity_matrix[candidate_index][selected_index]
                        for selected_index in selected_indices
                    )

                else:

                    redundancy = 0.0

                mmr_score = (
                    lambda_mult * relevance
                    -
                    (1 - lambda_mult) * redundancy
                )

                if mmr_score > best_mmr_score:

                    best_mmr_score = mmr_score
                    best_index = candidate_index

            selected_indices.append(best_index)

            remaining_indices.remove(best_index)
            payload = documents[best_index].payload or {}
            selection_details.append({
                "document_id": payload.get("document_id"),
                "chunk_id": payload.get("chunk_id"),
                "source": payload.get("source"),
                "page": payload.get("page"),
                "cross_encoder_score": float(relevance_scores[best_index]),
                "normalized_relevance": float(normalized_scores[best_index]),
                "mmr_score": float(best_mmr_score),
            })






        # Preserve original Cross-Encoder scores
        selected_results = [
            reranked_results[index]
            for index in selected_indices
        ]
        self.last_mmr_details = selection_details


        return selected_results

    # --------------------------------------------------
    # MAIN HYBRID SEARCH PIPELINE
    # --------------------------------------------------

    def search(
        self,
        query,
        retrieval_limit=10,
        final_limit=3,
        document_id=None
    ):



        if document_id is not None:
            import uuid
            try:
                document_id = str(uuid.UUID(str(document_id)))
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError("document_id must be a valid UUID") from exc

        # STEP 1: Generate multiple queries


        queries = self.multi_query.generate_queries(query)
        self.last_metadata = {
            "generated_queries": queries,
            "document_id": document_id,
            "retrieval_limit_per_list": retrieval_limit,
            "final_limit": final_limit,
            "rrf_k": settings.rrf_k,
            "mmr_lambda": settings.mmr_lambda,
            "score_semantics": {
                "dense": "Qdrant dense similarity score",
                "bm25": "Qdrant BM25 ranking score",
                "rrf": "Sum of reciprocal ranks, 1 / (k + rank)",
                "cross_encoder": "Raw relevance scores, not probabilities; maximum across queries",
                "mmr": "Lambda-weighted normalized relevance minus cosine redundancy",
            },
        }

        # STEP 2: Retrieve candidates for all queries


        result_lists = self.multi_query_retrieval(
            queries,
            retrieval_limit,
            document_id
        )
        def describe(document, rank, score=None):
            payload = document.payload or {}
            entry = {
                "rank": rank,
                "document_id": payload.get("document_id"),
                "chunk_id": payload.get("chunk_id"),
                "source": payload.get("source"),
                "page": payload.get("page"),
            }
            if score is not None:
                entry["score"] = float(score)
            return entry
        self.last_metadata["per_query_results"] = [
            {
                "query": item["query"], "retriever": item["retriever"],
                "results": [
                    describe(doc, rank, getattr(doc, "score", None))
                    for rank, doc in enumerate(item["results"][:5], start=1)
                ],
            }
            for item in self._retrieval_lists
        ]

        # STEP 3: Global RRF


        hybrid_results = self.reciprocal_rank_fusion(result_lists, k=settings.rrf_k)
        self.last_metadata["rrf_results"] = [
            describe(doc, rank, self.last_rrf_scores.get(self.get_chunk_key(doc)))
            for rank, doc in enumerate(hybrid_results[:20], start=1)
        ]
        self.last_metadata.update({
            "retrieval_list_count": len(result_lists),
            "candidate_count": len(hybrid_results),
        })

        # STEP 4: Cross-Encoder Reranking


        reranked_results = self.reranker.rerank(
            queries,
            hybrid_results
        )
        self.last_metadata["reranked_count"] = len(reranked_results)
        self.last_metadata["reranker_score_semantics"] = (
            "Raw cross-encoder relevance scores; not probabilities. "
            "Each candidate uses its maximum score across generated queries."
        )
        self.last_metadata["reranked_results"] = [
            describe(doc, rank, score)
            for rank, (doc, score) in enumerate(reranked_results[:10], start=1)
        ]

        # STEP 5: MMR Selection


        final_results = self.select_mmr(
            reranked_results,
            top_k=final_limit,
            lambda_mult=settings.mmr_lambda
        )
        self.last_metadata["selected_count"] = len(final_results)
        self.last_metadata["mmr_selected"] = [
            describe(doc, rank, score)
            for rank, (doc, score) in enumerate(final_results, start=1)
        ]
        self.last_metadata["mmr_scoring"] = getattr(self, "last_mmr_details", [])
        return final_results


# --------------------------------------------------
# STANDALONE TEST
# --------------------------------------------------

if __name__ == "__main__":

    retriever = HybridRetriever()

    query = input("\nEnter your question: ")

    retriever.search(
        query,
        retrieval_limit=10,
        final_limit=5,
        document_id=input("Document UUID (blank for all): ").strip() or None
    )

from generation.rag_helpers import ANSWER_RULES, PROMPTS


class ContextBuilder:

    def __init__(self, max_context_chars=6000):

        self.max_context_chars = max_context_chars

    # --------------------------------------------------
    # BUILD CONTEXT WITH SOURCE REFERENCES
    # --------------------------------------------------

    def build_context_with_sources(self, reranked_results):

        context_parts = []
        sources = []

        source_mapping = {}

        current_length = 0

        for rank, (document, score) in enumerate(
            reranked_results,
            start=1
        ):

            payload = document.payload

            text = payload.get("text", "").strip()

            source = payload.get("source", "Unknown")

            page = payload.get("page")

            # Skip empty chunks
            if not text:
                continue

            # ------------------------------------------
            # STEP 1: Identify source and page
            # ------------------------------------------

            document_id = payload.get("document_id")
            source_key = (document_id, source, page)

            # Reuse citation ID for same source and page
            if source_key in source_mapping:

                citation_id = source_mapping[source_key]
                source_record = next(
                    item for item in sources if item["citation_id"] == citation_id
                )
                chunk_id = payload.get("chunk_id")
                if chunk_id is not None and chunk_id not in source_record["chunk_ids"]:
                    source_record["chunk_ids"].append(chunk_id)

            else:

                citation_id = f"S{len(sources) + 1}"

            # ------------------------------------------
            # STEP 2: Construct context block
            # ------------------------------------------

            document_context = (
                f"[{citation_id}]\n"
                f"Source: {source}\n"
                f"Page: {page}\n"
                f"Retrieval Rank: {rank}\n"
                f"Content:\n{text}\n"
            )

            # ------------------------------------------
            # STEP 3: Check context size
            # ------------------------------------------

            if (
                current_length + len(document_context)
                > self.max_context_chars
            ):


                continue

            # ------------------------------------------
            # STEP 4: Add context
            # ------------------------------------------

            context_parts.append(document_context)

            current_length += len(document_context)

            # Add source only after successful inclusion
            if source_key not in source_mapping:

                source_mapping[source_key] = citation_id

                sources.append({
                    "citation_id": citation_id,
                    "source": source,
                    "page": page,
                    "document_id": document_id,
                    "chunk_ids": [payload.get("chunk_id")] if payload.get("chunk_id") is not None else [],
                })

        context = "\n".join(context_parts)







        return context, sources

    # --------------------------------------------------
    # BUILD CONTEXT ONLY
    # --------------------------------------------------

    def build_context(self, reranked_results):

        context, sources = self.build_context_with_sources(
            reranked_results
        )

        return context

    # --------------------------------------------------
    # BUILD LLM PROMPT
    # --------------------------------------------------

    def build_prompt(self, query, context, intent="answer"):

        if intent in PROMPTS:
            intent_rules = PROMPTS[intent]
            if intent == "generate":
                intent_rules += "\n" + ANSWER_RULES
            return (
                f"{intent_rules}\n- Cite only the IDs shown in the context, written like [S1].\n\n"
                f"CONTEXT:\n\n{context}\n\nREQUEST:\n\n{query}\n"
            )

        prompt = f"""
You are a helpful AI assistant.

Your task is to answer the user's question using
ONLY the information provided in the context.

INSTRUCTIONS:

1. Understand the user's question carefully.
2. Extract relevant information from the context.
3. Combine information from multiple chunks when necessary.
4. Do not introduce external knowledge.
5. Do not invent facts, statistics, or explanations.
6. If the context does not contain enough information,
   clearly state that.

CITATION RULES:

1. Every factual statement must have at least one citation.
2. Never leave introductory or concluding factual statements uncited.
3. Use citation IDs provided in the context.
4. Use this format: [S1], [S2].
5. Place citations immediately after the claims they support.
6. Use multiple citations when multiple sources support a claim.
7. Never invent citation IDs.
8. Do not cite sources that do not support the statement.
9. If information is unavailable in the context, explicitly say so.
10. Write citations only with square brackets, once per claim.
{ANSWER_RULES}

CONTEXT:

{context}

USER QUESTION:

{query}

ANSWER:
"""

        return prompt

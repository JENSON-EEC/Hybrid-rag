"""Reusable RAG orchestration plus a small interactive CLI entry point."""
from config.settings import settings
from generation import rag_helpers as helpers
from generation.citation_validator import CitationValidator
from generation.context_builder import ContextBuilder
from generation.document_chunks import DocumentChunkRetriever
from generation.llm import LLMGenerator
from generation.semantic_verifier import SemanticCitationVerifier
from retrieval.hybrid_search import HybridRetriever


class RAGPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()
        self.context_builder = ContextBuilder(max_context_chars=settings.max_context_chars)
        self.llm = LLMGenerator()
        self.citation_validator = CitationValidator()
        self.semantic_verifier = SemanticCitationVerifier()
        self.chunk_loader = DocumentChunkRetriever().get_all_chunks

    def ask(self, query: str, document_id: str | None = None) -> dict:
        intent = helpers.detect_intent(query)
        loader = getattr(self, "chunk_loader", None)
        note, budget = "", max(settings.max_context_chars, 9000)
        extraction_context_budget = None
        if intent == "extract" and document_id and loader:
            results, note = helpers.select_pages(loader(document_id), query, 7000)
            metadata = {"mode": "page_order"}
            extraction_context_budget = max(
                budget,
                sum(len(point.payload.get("text", "")) + 180 for point, _ in results),
            )
        else:
            results = self.retriever.search(
                query=query,
                retrieval_limit=settings.retrieval_limit,
                final_limit=settings.final_limit,
                document_id=document_id,
            )
            metadata = dict(getattr(self.retriever, "last_metadata", {}))
            if loader:
                results = helpers.expand_to_pages(results, loader)
        builder = self.context_builder
        if loader:
            # Room for whole pages; block headers need a little extra space.
            builder = ContextBuilder(max_context_chars=extraction_context_budget or budget)
        context, sources = builder.build_context_with_sources(results)
        if not context.strip():
            answer = note or "I don't have enough relevant information in the indexed documents to answer this question."
        else:
            prompt = builder.build_prompt(query, context) if intent == "answer" \
                else builder.build_prompt(query, context, intent)
            answer = helpers.normalize_citations(self.llm.generate(prompt))
        citation_validation = self.citation_validator.validate(answer, sources)
        if intent == "extract":
            # Copied text is checked against the source instead of by a second LLM call.
            citation_validation["unverified_options"] = helpers.unverified_options(answer, context)
            semantic_validation = {"verification_status": "NOT_CHECKED", "results": []}
        else:
            semantic_validation = self.semantic_verifier.verify(answer=answer, context=context)
        for source in sources:
            source["evidence"] = "\n\n".join(
                point.payload.get("text", "") for point, _ in results
                if point.payload.get("page") == source.get("page")
                and point.payload.get("document_id") == source.get("document_id"))
        if note and context.strip():
            answer = f"{answer}\n\n_{note}_"
        return {
            "question": query,
            "intent": intent,
            "answer": answer,
            "sources": sources,
            "citation_validation": citation_validation,
            "semantic_validation": semantic_validation,
            "retrieval_metadata": metadata,
        }


if __name__ == "__main__":
    rag = RAGPipeline()
    document_id = input("Document UUID (blank for collection-wide retrieval): ").strip() or None
    while True:
        query = input("\nAsk a question (type exit to stop): ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue
        print(rag.ask(query=query, document_id=document_id)["answer"])

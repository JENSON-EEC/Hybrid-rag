from retrieval.hybrid_search import HybridRetriever
from generation.context_builder import ContextBuilder


# Initialize retrieval
retriever = HybridRetriever()

# Initialize context builder
builder = ContextBuilder(max_context_chars=6000)

# Get user query
query = input("\nEnter your question: ")

# Retrieve and rerank documents
results = retriever.search(
    query,
    retrieval_limit=4,
    final_limit=3
)

# Build context
context = builder.build_context(results)

# Build final prompt
prompt = builder.build_prompt(query, context)

print("\n========== GENERATED CONTEXT ==========")
print(context)

print("\n========== FINAL LLM PROMPT ==========")
print(prompt)
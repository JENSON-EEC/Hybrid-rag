import json
from generation.llm import LLMGenerator


class MultiQueryGenerator:

    def __init__(self):
        self.llm = LLMGenerator()

    def generate_queries(self, question):

        prompt = f"""
You are an expert search query generator for a RAG system.

Generate exactly 5 different search queries for the user's question.

Rules:
1. The first query must preserve the original question.
2. Other queries must explore different aspects of the question.
3. Include important technical terms and concepts.
4. Avoid repetitive queries.
5. Return ONLY a valid JSON array of strings.

User question:
{question}

Example output:
[
    "Original question",
    "First specific search query",
    "Second specific search query",
    "Third specific search query",
    "Fourth specific search query"
]
"""

        try:
            response = self.llm.generate(prompt)
        except Exception:
            # Query expansion is optional; preserve the user's exact query.
            return [question]

        try:
            queries = json.loads(response)

            if not isinstance(queries, list):
                raise ValueError("Expected a JSON list")

            queries = [
                query.strip()
                for query in queries
                if isinstance(query, str) and query.strip()
            ]

            if not queries:
                raise ValueError("No valid queries generated")

            queries = list(dict.fromkeys(queries))

            # Ensure the original question is included
            if question not in queries:
                queries.insert(0, question)

            queries = queries[:5]

        except (json.JSONDecodeError, ValueError):
            queries = [question]
        return queries

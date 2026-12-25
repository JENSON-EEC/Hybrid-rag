from retrieval.multi_query import MultiQueryGenerator


generator = MultiQueryGenerator()

question = input("Enter your question: ")

queries = generator.generate_queries(question)

print("\nTotal queries:", len(queries))
from generation.llm import LLMGenerator


llm = LLMGenerator()

prompt = """
Explain supervised learning in simple terms.

Give one example.
"""

answer = llm.generate(prompt)

print("\n========== GROQ RESPONSE ==========\n")

print(answer)
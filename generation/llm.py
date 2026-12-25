import os

from dotenv import load_dotenv


class LLMGenerator:

    def __init__(self):

        load_dotenv()

        self.api_key = os.getenv("GROQ_API_KEY")

        self.model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-20b"
        )

        self.client = None

    def generate(self, prompt):

        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")
        if self.client is None:
            from groq import Groq
            self.client = Groq(api_key=self.api_key)

        # gpt-oss models spend part of the token budget on reasoning, so keep
        # the effort low to leave room for the visible answer.
        extra = {"reasoning_effort": "low"} if "gpt-oss" in self.model else {}

        response = self.client.chat.completions.create(

            **extra,

            model=self.model,

            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful AI assistant. "
                        "Answer accurately using the provided "
                        "retrieved context. Do not invent facts "
                        "that are not supported by the context."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            max_completion_tokens=2048

        )

        return response.choices[0].message.content or ""

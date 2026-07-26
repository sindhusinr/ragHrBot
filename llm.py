from google import genai
from dotenv import load_dotenv
import os

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def query_llm_with_context(query: str, context: str):
    system_instruction = """
You are a helpful assistant for answering user queries based on the provided context.

Use only the provided context to answer the question.
Do not make assumptions beyond the context.
If the context does not contain enough information, clearly say that you cannot answer based on the given context.
"""

    prompt = f"""
Context:
{context}

Question:
{query}
"""

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
        config={
            "system_instruction": system_instruction,
            "temperature": 0.4,
        }
    )

    return response.text
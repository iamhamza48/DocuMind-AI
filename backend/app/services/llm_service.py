from huggingface_hub import InferenceClient

from app.core.config import settings


if not settings.HF_TOKEN:
    raise ValueError("HF_TOKEN is missing. Add it inside your .env file.")


client = InferenceClient(
    api_key=settings.HF_TOKEN
)


def build_context(retrieved_chunks: list) -> str:
    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"""
Source {index}
Document ID: {chunk.get("document_id", "unknown")}
File: {chunk["file_name"]}
Page: {chunk["page_number"]}
Text:
{chunk["chunk_text"]}
"""
        )

    return "\n".join(context_parts)


def generate_answer(question: str, retrieved_chunks: list) -> str:
    context = build_context(retrieved_chunks)

    prompt = f"""
You are DocuMind AI, a PDF question-answering assistant.

Rules:
1. Answer only using the provided context.
2. If the answer is not present in the context, say:
   "I could not find this information in the uploaded document."
3. Do not invent facts.
4. Keep the answer clear and concise.
5. Mention source page numbers when useful.

Context:
{context}

Question:
{question}

Answer:
"""

    completion = client.chat.completions.create(
        model=settings.HF_LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=300,
        temperature=0.2
    )

    return completion.choices[0].message.content
import logging
from typing import NamedTuple

from huggingface_hub import InferenceClient

from app.core.config import settings
from app.services.citation_service import NOT_FOUND_RESPONSE
from app.services.prompt_registry import get_prompt


logger = logging.getLogger(__name__)
# Prompt versions are operational diagnostics, so keep them visible at INFO.
logger.setLevel(logging.INFO)


class GeneratedAnswer(NamedTuple):
    answer: str
    prompt_version: str


if not settings.HF_TOKEN:
    raise ValueError("HF_TOKEN is missing. Add it inside your .env file.")


client = InferenceClient(
    api_key=settings.HF_TOKEN
)


def build_context(retrieved_chunks: list) -> str:
    context_parts = []

    for chunk in retrieved_chunks:
        source_tag = chunk["source_tag"]
        context_parts.append(
            f"""
Source [{source_tag}]
Document ID: {chunk.get("document_id", "unknown")}
File: {chunk["file_name"]}
Page: {chunk["page_number"]}
Text:
{chunk["chunk_text"]}
"""
        )

    return "\n".join(context_parts)


def generate_answer(question: str, retrieved_chunks: list) -> GeneratedAnswer:
    context = build_context(retrieved_chunks)
    prompt_template = get_prompt("answer")
    prompt = prompt_template.render(
        context=context,
        question=question,
        not_found_response=NOT_FOUND_RESPONSE
    )
    logger.info(
        "Generating answer with prompt_version=%s",
        prompt_template.qualified_version
    )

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

    return GeneratedAnswer(
        answer=completion.choices[0].message.content,
        prompt_version=prompt_template.qualified_version
    )

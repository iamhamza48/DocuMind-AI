from typing import List, Dict, Any

from huggingface_hub import InferenceClient

from app.core.config import settings


if not settings.HF_TOKEN:
    raise ValueError("HF_TOKEN is missing. Add it inside your .env file.")


client = InferenceClient(
    provider="hf-inference",
    api_key=settings.HF_TOKEN
)


def _normalize_embedding_output(output):
    """
    Hugging Face feature_extraction may return:
    - [float, float, float]
    - [[float, float, float]]
    - NumPy-like object

    This helper makes sure we always return List[float].
    """

    if hasattr(output, "tolist"):
        output = output.tolist()

    if isinstance(output, list) and len(output) > 0:
        if isinstance(output[0], list):
            return output[0]

    return output


def create_embedding(text: str) -> List[float]:
    output = client.feature_extraction(
        text,
        model=settings.HF_EMBEDDING_MODEL
    )

    embedding = _normalize_embedding_output(output)

    return embedding


def create_embeddings_for_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    embedded_chunks = []

    for index, chunk in enumerate(chunks):
        embedding = create_embedding(chunk["chunk_text"])

        embedded_chunks.append({
            "chunk_index": index,
            "page_number": chunk["page_number"],
            "chunk_text": chunk["chunk_text"],
            "embedding": embedding
        })

    return embedded_chunks


def get_embedding_model_name() -> str:
    return settings.HF_EMBEDDING_MODEL
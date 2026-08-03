import logging
from functools import lru_cache
from typing import NamedTuple

from app.core.config import settings
from app.services.hybrid_retrieval_service import search_hybrid_chunks


logger = logging.getLogger(__name__)


class RerankResult(NamedTuple):
    chunks: list
    applied: bool


@lru_cache(maxsize=1)
def _load_reranker():
    try:
        # Importing lazily lets the API start even if the local ML runtime or
        # model download is unavailable; chat can then use hybrid fallback.
        from sentence_transformers import CrossEncoder

        return CrossEncoder(settings.HF_RERANKER_MODEL), None
    except Exception as error:
        return None, error


def get_reranker_model():
    model, load_error = _load_reranker()

    if load_error is not None:
        raise RuntimeError("The reranker model could not be loaded") from load_error

    return model


def rerank_chunks(question: str, candidates: list, top_k: int):
    fallback = [
        {**chunk, "reranker_score": None, "reranker_rank": None}
        for chunk in candidates[:top_k]
    ]

    if not candidates:
        return RerankResult(chunks=[], applied=True)

    try:
        model = get_reranker_model()
        pairs = [(question, chunk["chunk_text"]) for chunk in candidates]
        scores = model.predict(
            pairs,
            batch_size=len(pairs),
            show_progress_bar=False
        )

        if len(scores) != len(candidates):
            raise ValueError("Reranker returned an unexpected number of scores")

        scored = [
            {**chunk, "reranker_score": round(float(score), 6)}
            for chunk, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda chunk: chunk["reranker_score"], reverse=True)

        for rank, chunk in enumerate(scored, start=1):
            chunk["reranker_rank"] = rank

        return RerankResult(chunks=scored[:top_k], applied=True)
    except Exception:
        logger.exception("Reranking failed; using hybrid retrieval order")
        return RerankResult(chunks=fallback, applied=False)


def search_reranked_chunks(
    question: str,
    question_embedding: list,
    document_id: str,
    top_k: int = settings.RERANKER_FINAL_K
):
    candidates = search_hybrid_chunks(
        question=question,
        question_embedding=question_embedding,
        document_id=document_id,
        top_k=settings.RERANKER_CANDIDATE_K,
        candidate_k=settings.RERANKER_CANDIDATE_K
    )
    return rerank_chunks(question, candidates, top_k)

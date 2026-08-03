from app.services.bm25_service import search_bm25_chunks
from app.core.config import settings
from app.services.vector_store_service import search_similar_chunks


RRF_K = 60
DEFAULT_CANDIDATE_K = settings.RERANKER_CANDIDATE_K


def reciprocal_rank_fusion(
    vector_results: list,
    bm25_results: list,
    top_k: int,
    rrf_k: int = RRF_K
):
    fused = {}

    for rank_field, results in (
        ("vector_rank", vector_results),
        ("bm25_rank", bm25_results)
    ):
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    **result,
                    "distance": None,
                    "bm25_score": None,
                    "vector_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0
                }

            item = fused[chunk_id]
            item[rank_field] = rank
            item["rrf_score"] += 1 / (rrf_k + rank)

            # Raw scores remain useful for debugging even though fusion uses
            # ranks because vector distance and BM25 score are incomparable.
            if "distance" in result:
                item["distance"] = result["distance"]
            if "bm25_score" in result:
                item["bm25_score"] = result["bm25_score"]

    ranked = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    for item in ranked:
        item["rrf_score"] = round(item["rrf_score"], 6)

    return ranked[:top_k]


def search_hybrid_chunks(
    question: str,
    question_embedding: list,
    document_id: str,
    top_k: int = 3,
    candidate_k: int = DEFAULT_CANDIDATE_K
):
    vector_results = search_similar_chunks(
        question_embedding=question_embedding,
        document_id=document_id,
        top_k=candidate_k
    )
    bm25_results = search_bm25_chunks(
        question=question,
        document_id=document_id,
        top_k=candidate_k
    )

    return reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        top_k=top_k
    )

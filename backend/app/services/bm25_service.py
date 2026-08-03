import re

from rank_bm25 import BM25Okapi

from app.services.vector_store_service import get_chunks_by_document


WORD_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
_index_cache = {}


def tokenize_text(text: str) -> list[str]:
    # BM25 compares exact tokens, so documents and questions must use the
    # same normalization instead of being split differently by punctuation.
    return WORD_PATTERN.findall(text.lower())


def _get_document_index(document_id: str):
    if document_id not in _index_cache:
        chunks = get_chunks_by_document(document_id)
        tokenized_chunks = [
            tokenize_text(chunk["chunk_text"])
            for chunk in chunks
        ]

        index = BM25Okapi(tokenized_chunks) if chunks else None
        _index_cache[document_id] = (index, chunks)

    return _index_cache[document_id]


def invalidate_bm25_index(document_id: str) -> None:
    # Invalidation avoids serving a stale lexical index if ingestion later
    # gains support for adding more chunks to an existing document ID.
    _index_cache.pop(document_id, None)


def search_bm25_chunks(
    question: str,
    document_id: str,
    top_k: int = 20
):
    index, chunks = _get_document_index(document_id)
    query_tokens = tokenize_text(question)

    if index is None or not query_tokens:
        return []

    scores = index.get_scores(query_tokens)
    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for chunk_index in ranked_indexes:
        score = float(scores[chunk_index])
        chunk_tokens = tokenize_text(chunks[chunk_index]["chunk_text"])

        # Okapi scores can be negative for tiny corpora, so actual token
        # overlap is a safer evidence test than requiring a positive score.
        if not set(query_tokens).intersection(chunk_tokens):
            continue

        results.append({
            **chunks[chunk_index],
            "bm25_score": round(score, 4)
        })

        if len(results) == top_k:
            break

    return results

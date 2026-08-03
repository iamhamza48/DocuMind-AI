from app.services.embedding_service import create_embedding
from app.services.reranker_service import search_reranked_chunks
from app.services.llm_service import generate_answer
from app.core.config import settings
from app.services.citation_service import (
    enforce_citations,
    label_source_chunks,
    validate_citations
)

def evaluate_retrieval(
    test_cases: list,
    document_id: str,
    top_k: int = settings.RERANKER_FINAL_K
):
    results = []
    passed_tests = 0

    for test_case in test_cases:
        question = test_case.question
        expected_page = test_case.expected_page

        question_embedding = create_embedding(question)

        retrieval = search_reranked_chunks(
            question=question,
            question_embedding=question_embedding,
            document_id=document_id,
            top_k=top_k
        )
        retrieved_chunks = label_source_chunks(retrieval.chunks)

        retrieved_pages = [
            chunk["page_number"]
            for chunk in retrieved_chunks
        ]

        passed = expected_page in retrieved_pages

        if passed:
            passed_tests += 1

        formatted_chunks = []

        for chunk in retrieved_chunks:
            formatted_chunks.append({
                "source_tag": chunk["source_tag"],
                "page_number": chunk["page_number"],
                "file_name": chunk["file_name"],
                "chunk_index": chunk["chunk_index"],
                "distance": chunk["distance"],
                "bm25_score": chunk["bm25_score"],
                "vector_rank": chunk["vector_rank"],
                "bm25_rank": chunk["bm25_rank"],
                "rrf_score": chunk["rrf_score"],
                "reranker_score": chunk["reranker_score"],
                "reranker_rank": chunk["reranker_rank"],
                "chunk_preview": chunk["chunk_text"][:200]
            })

        results.append({
            "question": question,
            "expected_page": expected_page,
            "retrieved_pages": retrieved_pages,
            "passed": passed,
            "reranker_applied": retrieval.applied,
            "retrieved_chunks": formatted_chunks
        })

    total_tests = len(test_cases)
    failed_tests = total_tests - passed_tests

    accuracy = 0.0

    if total_tests > 0:
        accuracy = round((passed_tests / total_tests) * 100, 2)

    return {
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "accuracy": accuracy,
        "results": results
    }



def calculate_groundedness_score(answer: str, context: str) -> float:
    answer_words = set(answer.lower().split())
    context_words = set(context.lower().split())

    if not answer_words:
        return 0.0

    matched_words = answer_words.intersection(context_words)

    score = len(matched_words) / len(answer_words)

    return round(score * 100, 2)


def evaluate_answer_groundedness(
    question: str,
    document_id: str,
    top_k: int = settings.RERANKER_FINAL_K
):
    question_embedding = create_embedding(question)

    retrieval = search_reranked_chunks(
        question=question,
        question_embedding=question_embedding,
        document_id=document_id,
        top_k=top_k
    )
    retrieved_chunks = label_source_chunks(retrieval.chunks)

    generation = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks
    )
    citation_validation = validate_citations(
        answer=generation.answer,
        source_chunks=retrieved_chunks
    )
    answer = enforce_citations(generation.answer, citation_validation)

    context = " ".join(
        chunk["chunk_text"]
        for chunk in retrieved_chunks
    )

    groundedness_score = calculate_groundedness_score(
        answer=answer,
        context=context
    )

    possible_hallucination = groundedness_score < 40

    return {
        "question": question,
        "answer": answer,
        "prompt_version": generation.prompt_version,
        "reranker_applied": retrieval.applied,
        "citation_validation": citation_validation.to_dict(),
        "groundedness_score": groundedness_score,
        "possible_hallucination": possible_hallucination,
        "retrieved_context_preview": context[:500],
        "message": "Answer evaluation completed"
    }

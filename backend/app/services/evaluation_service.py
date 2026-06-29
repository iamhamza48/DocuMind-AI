from app.services.embedding_service import create_embedding
from app.services.vector_store_service import search_similar_chunks
from app.services.llm_service import generate_answer

def evaluate_retrieval(test_cases: list, top_k: int = 3):
    results = []
    passed_tests = 0

    for test_case in test_cases:
        question = test_case.question
        expected_page = test_case.expected_page

        question_embedding = create_embedding(question)

        retrieved_chunks = search_similar_chunks(
            question_embedding=question_embedding,
            top_k=top_k
        )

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
                "page_number": chunk["page_number"],
                "file_name": chunk["file_name"],
                "chunk_index": chunk["chunk_index"],
                "distance": chunk["distance"],
                "chunk_preview": chunk["chunk_text"][:200]
            })

        results.append({
            "question": question,
            "expected_page": expected_page,
            "retrieved_pages": retrieved_pages,
            "passed": passed,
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


def evaluate_answer_groundedness(question: str, top_k: int = 3):
    question_embedding = create_embedding(question)

    retrieved_chunks = search_similar_chunks(
        question_embedding=question_embedding,
        top_k=top_k
    )

    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks
    )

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
        "groundedness_score": groundedness_score,
        "possible_hallucination": possible_hallucination,
        "retrieved_context_preview": context[:500],
        "message": "Answer evaluation completed"
    }
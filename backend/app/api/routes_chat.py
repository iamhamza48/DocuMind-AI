from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import (
    RetrieveRequest,
    RetrieveResponse,
    AskRequest,
    AskResponse
)
from app.services.embedding_service import create_embedding
from app.services.vector_store_service import get_document_chunk_count
from app.services.reranker_service import search_reranked_chunks
from app.services.llm_service import generate_answer
from app.services.citation_service import (
    enforce_citations,
    label_source_chunks,
    validate_citations
)


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post("/retrieve-preview", response_model=RetrieveResponse)
def retrieve_preview(request: RetrieveRequest):
    if get_document_chunk_count(request.document_id) == 0:
        raise HTTPException(
            status_code=400,
            detail="No chunks found for the selected PDF. Upload it again."
        )

    try:
        question_embedding = create_embedding(request.question)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create question embedding: {str(error)}"
        )

    try:
        retrieval = search_reranked_chunks(
            question=request.question,
            question_embedding=question_embedding,
            document_id=request.document_id,
            top_k=request.top_k
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve chunks with hybrid search: {str(error)}"
        )

    labeled_chunks = label_source_chunks(retrieval.chunks)

    return {
        "question": request.question,
        "result_count": len(retrieval.chunks),
        "reranker_applied": retrieval.applied,
        "results": labeled_chunks
    }


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    if get_document_chunk_count(request.document_id) == 0:
        raise HTTPException(
            status_code=400,
            detail="No chunks found for the selected PDF. Upload it again."
        )

    try:
        question_embedding = create_embedding(request.question)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create question embedding: {str(error)}"
        )

    try:
        retrieval = search_reranked_chunks(
            question=request.question,
            question_embedding=question_embedding,
            document_id=request.document_id,
            top_k=request.top_k
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve chunks with hybrid search: {str(error)}"
        )

    try:
        labeled_chunks = label_source_chunks(retrieval.chunks)
        generation = generate_answer(
            question=request.question,
            retrieved_chunks=labeled_chunks
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate answer: {str(error)}"
        )

    citation_validation = validate_citations(
        answer=generation.answer,
        source_chunks=labeled_chunks
    )
    answer = enforce_citations(generation.answer, citation_validation)

    return {
        "question": request.question,
        "answer": answer,
        "prompt_version": generation.prompt_version,
        "reranker_applied": retrieval.applied,
        "citation_validation": citation_validation.to_dict(),
        "sources": labeled_chunks
    }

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

    return {
        "question": request.question,
        "result_count": len(retrieval.chunks),
        "reranker_applied": retrieval.applied,
        "results": retrieval.chunks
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
        answer = generate_answer(
            question=request.question,
            retrieved_chunks=retrieval.chunks
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate answer: {str(error)}"
        )

    return {
        "question": request.question,
        "answer": answer,
        "reranker_applied": retrieval.applied,
        "sources": retrieval.chunks
    }

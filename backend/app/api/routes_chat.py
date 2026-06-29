from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import (
    RetrieveRequest,
    RetrieveResponse,
    AskRequest,
    AskResponse
)
from app.services.embedding_service import create_embedding
from app.services.vector_store_service import (
    search_similar_chunks,
    get_collection_count
)
from app.services.llm_service import generate_answer


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


@router.post("/retrieve-preview", response_model=RetrieveResponse)
def retrieve_preview(request: RetrieveRequest):
    if get_collection_count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No document chunks found in vector database. Upload a PDF first."
        )

    try:
        question_embedding = create_embedding(request.question)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create question embedding: {str(error)}"
        )

    try:
        results = search_similar_chunks(
            question_embedding=question_embedding,
            top_k=request.top_k
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve chunks from vector database: {str(error)}"
        )

    return {
        "question": request.question,
        "result_count": len(results),
        "results": results
    }


@router.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    if get_collection_count() == 0:
        raise HTTPException(
            status_code=400,
            detail="No document chunks found in vector database. Upload a PDF first."
        )

    try:
        question_embedding = create_embedding(request.question)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create question embedding: {str(error)}"
        )

    try:
        retrieved_chunks = search_similar_chunks(
            question_embedding=question_embedding,
            top_k=request.top_k
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve chunks from vector database: {str(error)}"
        )

    try:
        answer = generate_answer(
            question=request.question,
            retrieved_chunks=retrieved_chunks
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate answer: {str(error)}"
        )

    return {
        "question": request.question,
        "answer": answer,
        "sources": retrieved_chunks
    }
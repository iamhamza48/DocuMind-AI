from fastapi import APIRouter, HTTPException

from app.schemas.evaluation_schema import (
    RetrievalEvaluationRequest,
    RetrievalEvaluationResponse,
    AnswerEvaluationRequest,
    AnswerEvaluationResponse
)
from app.services.evaluation_service import (
    evaluate_retrieval,
    evaluate_answer_groundedness
)
from app.services.vector_store_service import get_document_chunk_count


router = APIRouter(
    prefix="/evaluation",
    tags=["Evaluation"]
)


@router.post("/retrieval", response_model=RetrievalEvaluationResponse)
def retrieval_evaluation(request: RetrievalEvaluationRequest):
    if get_document_chunk_count(request.document_id) == 0:
        raise HTTPException(
            status_code=400,
            detail="No chunks found for the selected PDF. Upload it again."
        )

    try:
        evaluation_result = evaluate_retrieval(
            test_cases=request.test_cases,
            document_id=request.document_id,
            top_k=request.top_k
        )

        return evaluation_result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to evaluate retrieval: {str(error)}"
        )
@router.post("/answer", response_model=AnswerEvaluationResponse)
def answer_evaluation(request: AnswerEvaluationRequest):
    if get_document_chunk_count(request.document_id) == 0:
        raise HTTPException(
            status_code=400,
            detail="No chunks found for the selected PDF. Upload it again."
        )

    try:
        evaluation_result = evaluate_answer_groundedness(
            question=request.question,
            document_id=request.document_id,
            top_k=request.top_k
        )

        return evaluation_result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to evaluate answer: {str(error)}"
        )

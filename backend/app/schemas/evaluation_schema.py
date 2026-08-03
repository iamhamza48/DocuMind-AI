from pydantic import BaseModel, Field
from typing import List

from app.core.config import settings
from app.schemas.chat_schema import CitationValidationResult


class RetrievalTestCase(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        description="Question to test retrieval quality"
    )
    expected_page: int = Field(
        ge=1,
        description="Page number expected to appear in retrieved chunks"
    )


class RetrievalEvaluationRequest(BaseModel):
    document_id: str = Field(
        min_length=1,
        max_length=100,
        description="ID of the PDF evaluated by every test case in this batch"
    )
    test_cases: List[RetrievalTestCase]
    top_k: int = Field(
        default=settings.RERANKER_FINAL_K,
        ge=1,
        le=5,
        description="Number of chunks retrieved for each question"
    )


class RetrievedEvaluationChunk(BaseModel):
    source_tag: str
    page_number: int
    file_name: str
    chunk_index: int
    distance: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float
    reranker_score: float | None = None
    reranker_rank: int | None = None
    chunk_preview: str


class RetrievalEvaluationResult(BaseModel):
    question: str
    expected_page: int
    retrieved_pages: List[int]
    passed: bool
    reranker_applied: bool
    retrieved_chunks: List[RetrievedEvaluationChunk]


class RetrievalEvaluationResponse(BaseModel):
    total_tests: int
    passed_tests: int
    failed_tests: int
    accuracy: float
    results: List[RetrievalEvaluationResult]
    

class AnswerEvaluationRequest(BaseModel):
    document_id: str = Field(
        min_length=1,
        max_length=100,
        description="ID of the PDF used to retrieve answer context"
    )
    question: str = Field(
        min_length=3,
        max_length=500,
        description="Question to answer and evaluate"
    )
    top_k: int = Field(
        default=settings.RERANKER_FINAL_K,
        ge=1,
        le=5,
        description="Number of chunks used for answer generation"
    )
class AnswerEvaluationResponse(BaseModel):
    question: str
    answer: str
    prompt_version: str
    reranker_applied: bool
    citation_validation: CitationValidationResult
    groundedness_score: float
    possible_hallucination: bool
    retrieved_context_preview: str
    message: str

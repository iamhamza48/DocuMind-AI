from pydantic import BaseModel, Field
from typing import List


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
    test_cases: List[RetrievalTestCase]
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of chunks retrieved for each question"
    )


class RetrievedEvaluationChunk(BaseModel):
    page_number: int
    file_name: str
    chunk_index: int
    distance: float
    chunk_preview: str


class RetrievalEvaluationResult(BaseModel):
    question: str
    expected_page: int
    retrieved_pages: List[int]
    passed: bool
    retrieved_chunks: List[RetrievedEvaluationChunk]


class RetrievalEvaluationResponse(BaseModel):
    total_tests: int
    passed_tests: int
    failed_tests: int
    accuracy: float
    results: List[RetrievalEvaluationResult]
    

class AnswerEvaluationRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        description="Question to answer and evaluate"
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of chunks used for answer generation"
    )
class AnswerEvaluationResponse(BaseModel):
    question: str
    answer: str
    groundedness_score: float
    possible_hallucination: bool
    retrieved_context_preview: str
    message: str
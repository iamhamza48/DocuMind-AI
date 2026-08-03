from pydantic import BaseModel, Field
from typing import List

from app.core.config import settings


class Source(BaseModel):
    file_name: str
    page_number: int
    chunk_text: str


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        description="User question about the uploaded PDF"
    )


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: List[Source]


class RetrieveRequest(BaseModel):
    # The backend must not guess which upload is active, because different
    # users may be asking questions about different PDFs at the same time.
    document_id: str = Field(
        min_length=1,
        max_length=100,
        description="ID of the uploaded PDF whose chunks should be searched"
    )
    question: str = Field(
        min_length=3,
        max_length=500,
        description="Question used to retrieve relevant PDF chunks"
    )
    top_k: int = Field(
        default=settings.RERANKER_FINAL_K,
        ge=1,
        le=5,
        description="Number of relevant chunks to retrieve"
    )


class RetrievedChunk(BaseModel):
    source_tag: str
    chunk_id: str
    chunk_text: str
    document_id: str | None = None
    file_name: str
    page_number: int
    chunk_index: int
    distance: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float
    reranker_score: float | None = None
    reranker_rank: int | None = None


class RetrieveResponse(BaseModel):
    question: str
    result_count: int
    reranker_applied: bool
    results: List[RetrievedChunk]


class AskRequest(BaseModel):
    # Keeping the document scope in the request makes answer generation
    # reproducible instead of depending on mutable server-side selection.
    document_id: str = Field(
        min_length=1,
        max_length=100,
        description="ID of the uploaded PDF to answer questions about"
    )
    question: str = Field(
        min_length=3,
        max_length=500,
        description="User question to answer using retrieved PDF chunks"
    )
    top_k: int = Field(
        default=settings.RERANKER_FINAL_K,
        ge=1,
        le=5,
        description="Number of chunks to use as context"
    )


class CitationValidationResult(BaseModel):
    valid: bool
    cited_tags: List[str]
    invalid_tags: List[str]
    uncited_claims: List[str]


class AskResponse(BaseModel):
    question: str
    answer: str
    prompt_version: str
    reranker_applied: bool
    citation_validation: CitationValidationResult
    sources: List[RetrievedChunk]

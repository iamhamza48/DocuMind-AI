from pydantic import BaseModel, Field
from typing import List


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
    question: str = Field(
        min_length=3,
        max_length=500,
        description="Question used to retrieve relevant PDF chunks"
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of relevant chunks to retrieve"
    )


class RetrievedChunk(BaseModel):
    chunk_text: str
    document_id: str | None = None
    file_name: str
    page_number: int
    chunk_index: int
    distance: float


class RetrieveResponse(BaseModel):
    question: str
    result_count: int
    results: List[RetrievedChunk]


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        description="User question to answer using retrieved PDF chunks"
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of chunks to use as context"
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[RetrievedChunk]
from pydantic import BaseModel, Field
from typing import List


class EmbeddingRequest(BaseModel):
    text: str = Field(
        min_length=3,
        max_length=2000,
        description="Text to convert into an embedding vector"
    )


class EmbeddingPreviewResponse(BaseModel):
    text: str
    model: str
    embedding_dimension: int
    embedding_preview: List[float]


class ChunkEmbeddingInfo(BaseModel):
    chunk_index: int
    page_number: int
    embedding_dimension: int


class ChunkEmbeddingResponse(BaseModel):
    chunk_count: int
    embedded_chunk_count: int
    model: str
    chunks: List[ChunkEmbeddingInfo]
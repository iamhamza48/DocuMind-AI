from pydantic import BaseModel


class DocumentUploadResponse(BaseModel):
    document_id: str
    file_name: str
    file_path: str
    page_count: int
    chunk_count: int
    embedded_chunk_count: int
    stored_chunk_count: int
    collection_name: str
    total_vectors_in_db: int
    embedding_model: str
    text_preview: str
    message: str


class VectorDBStatsResponse(BaseModel):
    collection_name: str
    total_vectors: int
    database_path: str
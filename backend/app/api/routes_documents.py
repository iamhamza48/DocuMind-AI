import os
import uuid

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.core.config import settings
from app.schemas.document_schema import (
    DocumentUploadResponse,
    VectorDBStatsResponse
)
from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import create_chunks
from app.services.embedding_service import (
    create_embeddings_for_chunks,
    get_embedding_model_name
)
from app.services.vector_store_service import (
    store_chunks_in_vector_db,
    get_collection_count,
    get_vector_db_stats
)
from app.services.bm25_service import invalidate_bm25_index


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

    document_id = uuid.uuid4().hex

    original_file_name = os.path.basename(file.filename)
    saved_file_name = f"{document_id}_{original_file_name}"

    file_path = os.path.join(settings.UPLOAD_DIR, saved_file_name)

    content = await file.read()

    with open(file_path, "wb") as f:
        f.write(content)

    try:
        extracted_data = extract_text_from_pdf(file_path)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to extract text from PDF: {str(error)}"
        )

    text = extracted_data["text"]
    pages = extracted_data["pages"]
    page_count = extracted_data["page_count"]

    chunks = create_chunks(pages)

    try:
        embedded_chunks = create_embeddings_for_chunks(chunks)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create embeddings for chunks: {str(error)}"
        )

    try:
        store_result = store_chunks_in_vector_db(
            document_id=document_id,
            file_name=original_file_name,
            embedded_chunks=embedded_chunks
        )
        invalidate_bm25_index(document_id)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to store chunks in vector database: {str(error)}"
        )

    return {
        "document_id": document_id,
        "file_name": original_file_name,
        "file_path": file_path,
        "page_count": page_count,
        "chunk_count": len(chunks),
        "embedded_chunk_count": len(embedded_chunks),
        "stored_chunk_count": store_result["stored_chunk_count"],
        "collection_name": store_result["collection_name"],
        "total_vectors_in_db": get_collection_count(),
        "embedding_model": get_embedding_model_name(),
        "text_preview": text[:500],
        "message": "PDF uploaded, text extracted, chunks embedded, and stored in ChromaDB successfully"
    }


@router.get("/vector-db/stats", response_model=VectorDBStatsResponse)
def vector_db_stats():
    return get_vector_db_stats()

from fastapi import APIRouter, HTTPException

from app.schemas.embedding_schema import (
    EmbeddingRequest,
    EmbeddingPreviewResponse
)
from app.services.embedding_service import (
    create_embedding,
    get_embedding_model_name
)


router = APIRouter(
    prefix="/embeddings",
    tags=["Embeddings"]
)


@router.post("/preview", response_model=EmbeddingPreviewResponse)
def embedding_preview(request: EmbeddingRequest):
    try:
        embedding = create_embedding(request.text)
 
        return {
            "text": request.text,
            "model": get_embedding_model_name(),
            "embedding_dimension": len(embedding),
            "embedding_preview": embedding[:5]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create embedding: {str(error)}"
        )
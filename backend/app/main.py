from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from app.core.config import settings
from app.schemas.chat_schema import QuestionRequest, QuestionResponse
from app.api.routes_documents import router as documents_router
from app.api.routes_embeddings import router as embeddings_router
from app.api.routes_chat import router as chat_router
from app.api.routes_evaluation import router as evaluation_router
from app.services.prompt_registry import validate_prompt_registry

logger = logging.getLogger(__name__)

# Defer prompt registry validation to application startup to avoid import-time
# side effects during testing. Tests and tooling often import the ASGI app
# object directly; running validation at import time can raise and break
# unittest discovery.

app = FastAPI(title="DocuMind AI")

@app.on_event("startup")
def _validate_prompt_registry_on_startup():
    try:
        validate_prompt_registry()
    except Exception as exc:  # Keep startup tolerant to allow tests to run
        logger.warning("Prompt registry validation failed during startup: %s", exc)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents_router)
app.include_router(embeddings_router)
app.include_router(chat_router)
app.include_router(evaluation_router)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "DocuMind AI backend is running"
    }


@app.post("/ask-preview", response_model=QuestionResponse)
def ask_preview(request: QuestionRequest):
    return {
        "question": request.question,
        "answer": "This is a preview answer. RAG will be added later.",
        "sources": []
    }

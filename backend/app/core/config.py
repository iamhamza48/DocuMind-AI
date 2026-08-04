import os

from dotenv import load_dotenv


load_dotenv()


def parse_allowed_origins(origins: str) -> list[str]:
    """Convert a comma-separated origins setting into a clean list."""
    return [origin.strip() for origin in origins.split(",") if origin.strip()]


class Settings:
    HF_TOKEN: str | None = os.getenv("HF_TOKEN")

    HF_EMBEDDING_MODEL: str = os.getenv(
        "HF_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    HF_LLM_MODEL: str = os.getenv(
        "HF_LLM_MODEL",
        "openai/gpt-oss-120b:fastest"
    )

    # Chat does not need a judge; the offline runner validates this separately.
    HF_JUDGE_MODEL: str | None = os.getenv("HF_JUDGE_MODEL")
    HF_JUDGE_PROVIDER: str | None = os.getenv("HF_JUDGE_PROVIDER")

    HF_RERANKER_MODEL: str = os.getenv(
        "HF_RERANKER_MODEL",
        "cross-encoder/ms-marco-MiniLM-L6-v2"
    )
    RERANKER_CANDIDATE_K: int = int(
        os.getenv("RERANKER_CANDIDATE_K", "20")
    )
    RERANKER_FINAL_K: int = int(
        os.getenv("RERANKER_FINAL_K", "3")
    )

    ALLOWED_ORIGINS: list[str] = parse_allowed_origins(
        os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173"
        )
    )

    UPLOAD_DIR: str = "data/uploads"
    CHROMA_DB_PATH: str = "data/chroma_db"
    CHROMA_COLLECTION_NAME: str = "documind_documents"


settings = Settings()

if settings.RERANKER_CANDIDATE_K < 1:
    raise ValueError("RERANKER_CANDIDATE_K must be at least 1")
if not 1 <= settings.RERANKER_FINAL_K <= 5:
    raise ValueError("RERANKER_FINAL_K must be between 1 and 5")
if settings.RERANKER_FINAL_K > settings.RERANKER_CANDIDATE_K:
    raise ValueError("RERANKER_FINAL_K cannot exceed RERANKER_CANDIDATE_K")

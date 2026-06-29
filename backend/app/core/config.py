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

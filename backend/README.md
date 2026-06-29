## Current Progress

### Day 1: FastAPI API Foundation

Implemented the initial FastAPI backend for DocuMind AI.

Completed:
- Created FastAPI app
- Added health check route: `GET /health`
- Added preview question route: `POST /ask-preview`
- Added Pydantic request validation
- Tested API using Swagger UI

This step prepares the backend foundation for the future RAG pipeline.

### Step 2: Request and Response Schemas

Improved the API structure by adding Pydantic schemas.

Completed:
- Created `schemas/chat_schema.py`
- Added `QuestionRequest` model
- Added `QuestionResponse` model
- Added `Source` model for future RAG citations
- Added input validation using `Field`
- Used `response_model` for predictable API output

This step prepares the backend for returning grounded answers with source references

### Step 3: PDF Upload API

Implemented the first document-related API endpoint.

Completed:
- Created `api/routes_documents.py`
- Added `POST /documents/upload`
- Added PDF file upload support using FastAPI `UploadFile`
- Saved uploaded PDFs inside `data/uploads/`
- Added basic validation to allow only PDF files
- Added clean error response using `HTTPException`
- Created `DocumentUploadResponse` schema

This step prepares DocuMind AI for PDF text extraction in the next phase.

### Step 4: PDF Text Extraction

Added PDF text extraction after file upload.

Completed:
- Installed PyMuPDF
- Created `services/pdf_service.py`
- Extracted text page by page from uploaded PDFs
- Preserved page numbers during extraction
- Returned page count and text preview in API response
- Added error handling for failed PDF extraction

This step starts the document ingestion pipeline for the future RAG system.

### Step 5: Text Chunking

Added chunking to prepare extracted PDF text for future embedding and retrieval.

Completed:
- Updated PDF extraction to preserve page-wise text
- Created `services/chunking_service.py`
- Split page text into smaller chunks
- Added chunk overlap to preserve context
- Returned total chunk count after upload
- Preserved page numbers for future source references

This step prepares the document for embedding and vector database storage.

### Step 6: Hugging Face Embeddings

Replaced OpenAI/local embeddings with Hugging Face Inference API.

Completed:
- Added Hugging Face token support using `.env`
- Used `HF_TOKEN` for authentication
- Used `python-dotenv` to load environment variables
- Added `huggingface_hub` and `InferenceClient`
- Used `sentence-transformers/all-MiniLM-L6-v2`
- Created reusable `embedding_service.py`
- Added `POST /embeddings/preview`
- Generated embeddings for a test sentence
- Applied the same embedding function to PDF chunks
- Prepared embeddings for future vector database storage

This step connects the document ingestion pipeline with semantic vector representation.

### Step 7: Store Embeddings in ChromaDB

Added ChromaDB as the vector database for storing PDF chunk embeddings.

Completed:
- Installed `chromadb`
- Created persistent ChromaDB storage in `data/chroma_db/`
- Created `services/vector_store_service.py`
- Created/reused a Chroma collection named `documind_documents`
- Stored chunk text, embeddings, and metadata
- Added file name, page number, and chunk index as metadata
- Updated PDF upload flow to store embeddings after chunking
- Returned stored chunk count and total vectors in database

This step completes the storage part of the RAG ingestion pipeline.

### Step 8: Retrieve Relevant Chunks from ChromaDB

Added the retrieval part of the RAG pipeline.

Completed:
- Created `api/routes_chat.py`
- Added `POST /chat/retrieve-preview`
- Added retrieval request and response schemas
- Embedded the user question using Hugging Face
- Queried ChromaDB using the question embedding
- Returned top-k relevant chunks
- Returned source metadata including file name, page number, and chunk index

This step prepares the context that will later be sent to the LLM for grounded answer generation.

### Step 9: Grounded Answer Generation

Added the first full RAG answer endpoint.

Completed:
- Created `services/llm_service.py`
- Added Hugging Face LLM model configuration
- Built context from retrieved chunks
- Added grounded system prompt
- Created `POST /chat/ask`
- Retrieved relevant chunks from ChromaDB
- Sent context and question to the LLM
- Returned final answer with source chunks

This step turns DocuMind AI from a retrieval system into a basic RAG chatbot.

### Step 10: Retrieval Evaluation

Added a basic retrieval evaluation system for the RAG pipeline.

Completed:
- Created `schemas/evaluation_schema.py`
- Created `services/evaluation_service.py`
- Created `api/routes_evaluation.py`
- Added `POST /evaluation/retrieval`
- Evaluated whether expected source pages appear in top-k retrieved chunks
- Returned passed tests, failed tests, and retrieval accuracy

This step helps measure whether DocuMind AI retrieves the correct PDF chunks before generating answers.

### Step 11: Answer Groundedness Evaluation

Added a basic answer evaluation endpoint.

Completed:
- Added `POST /evaluation/answer`
- Retrieved top-k chunks for a user question
- Generated an answer using retrieved context
- Compared answer text with retrieved context
- Returned groundedness score
- Flagged possible hallucination when groundedness score is low

This step helps check whether generated answers are supported by retrieved PDF chunks.

### Step 12: Backend Cleanup and Professional Polish

Improved backend structure and reliability.

Completed:
- Added centralized settings in `core/config.py`
- Replaced direct `.env` loading inside services
- Added unique `document_id` for every uploaded PDF
- Updated ChromaDB chunk IDs to use `document_id`
- Prevented duplicate ID issues when uploading the same PDF multiple times
- Added document ID to vector metadata
- Added `GET /documents/vector-db/stats`
- Improved uploaded file naming
- Improved source metadata returned during retrieval

This step makes the backend cleaner, safer, and more professional before adding a frontend.
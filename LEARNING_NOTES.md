# Learning Notes

## Phase 1 — Hybrid Retrieval

- **Document-scoped retrieval** — A retrieval request explicitly identifies which document may supply results, preventing accidental searches across unrelated PDFs. It lives in `RetrieveRequest.document_id` and `AskRequest.document_id` in `backend/app/schemas/chat_schema.py`.
- **Metadata pre-filtering** — Restricting candidates by metadata before similarity ranking keeps unrelated documents out of the limited top-k result set. It lives in `search_similar_chunks()` in `backend/app/services/vector_store_service.py`.
- **Explicit parameter propagation** — Passing document scope through each application layer makes data flow visible and avoids unsafe shared server state. It connects the chat handlers in `backend/app/api/routes_chat.py` to `search_similar_chunks()`.
- **Lifting state up** — Shared React state belongs in the nearest common parent so sibling components can use the same value. The upload response now flows from `PdfUpload.handleUpload()` in `frontend/src/components/PdfUpload.jsx` toward `App`.
- **Single source of truth** — Keeping the selected upload in `App` gives upload and chat components one authoritative document identity. It flows through `frontend/src/App.jsx`, `ChatBox.jsx`, and `api/documindApi.js`.
- **Evaluation parity** — Quality checks must use the same document scope as production or they measure a different retrieval problem. The scope flows through `routes_evaluation.py` into `evaluation_service.py`.
- **Stable chunk identity** — RRF needs one key that identifies the same chunk across retrievers, so Chroma’s stored chunk ID is returned with both vector and keyword results. It is exposed by `search_similar_chunks()` and `get_chunks_by_document()` in `vector_store_service.py`.
- **BM25** — A lexical ranking algorithm that rewards query-term matches while discounting terms common across many chunks. Tokenization, caching, and lookup live in `backend/app/services/bm25_service.py`.
- **Reciprocal Rank Fusion (RRF)** — A score-fusion method that combines result ranks instead of incompatible raw scores using `1 / (k + rank)`. It lives in `reciprocal_rank_fusion()` in `backend/app/services/hybrid_retrieval_service.py`.
- **Shared retrieval path** — Production and evaluation should call the same retrieval function so measured quality reflects user-visible behavior. Both chat and evaluation now call `search_hybrid_chunks()`.
- **Optional retriever evidence** — A fused result may come from only one retriever, so vector distance, BM25 score, and individual ranks cannot all be required. These fields live in the chat and evaluation response schemas.
- **Deterministic unit test** — Testing fusion with fixed ranked lists isolates algorithm correctness from model and network variability. Phase 1 tests live in `backend/tests/test_hybrid_retrieval.py`.
- **Fail-fast validation** — Verifying the selected document before embedding or generation avoids unnecessary remote calls and clearer errors for stale IDs. It lives in `get_document_chunk_count()` and the chat/evaluation route guards.

## Phase 2 — Cross-Encoder Reranking

- **Candidate/final limits** — Retrieval first keeps a broad candidate pool for recall, then a smaller final set for precise LLM context. The configurable limits live in `backend/app/core/config.py`.
- **Cross-encoder** — A model that reads the question and one chunk together to produce a relevance score, trading extra latency for more precise ordering. Loading, batching, and scoring live in `backend/app/services/reranker_service.py`.
- **Graceful degradation** — When an optional quality stage fails, the pipeline keeps serving results from its last reliable stage and records that fallback. `rerank_chunks()` falls back to hybrid order when loading or inference fails.
- **Evaluation parity after reranking** — Evaluation must record whether reranking was applied so a fallback run is not mistaken for cross-encoder quality. It flows from `reranker_service.py` through chat and evaluation responses.
- **Nullable diagnostic** — A missing reranker score means the stage was not applied, which is different from a low relevance score. Nullable fields live in the response schemas and `SourceList.jsx`.
- **Batched inference** — Scoring all query/chunk pairs in one model call reduces repeated setup overhead while preserving one score per candidate. It is verified in `backend/tests/test_reranker_service.py`.

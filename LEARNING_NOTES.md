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

## Phase 3 — Citation Enforcement

- **Source tag** — A stable label such as `S1` connects an answer claim to one final retrieved chunk. Tags are assigned by `label_source_chunks()` in `backend/app/services/citation_service.py`.
- **Citation validation** — Deterministic checks reject invented tags and substantive sentences without an allowed tag. They live in `validate_citations()` in `backend/app/services/citation_service.py`.
- **Fail-closed enforcement** — When validation fails, the system returns a safe failure message instead of an untrusted draft. It lives in `enforce_citations()` and `ask_question()`.
- **Safe abstention** — The exact not-found response is accepted without a citation because it asserts no document fact. It is defined as `NOT_FOUND_RESPONSE` in `backend/app/services/citation_service.py`.
- **Structural versus semantic support** — A valid tag proves that a returned source was referenced, not that its text truly entails the claim; semantic faithfulness will be evaluated in Phase 6. Structural checks live in `validate_citations()`.
- **Citation diagnostics** — Validity, used tags, invented tags, and uncited claims make enforcement decisions inspectable. The API shape lives in `CitationValidationResult` in `backend/app/schemas/chat_schema.py`.

## Phase 4 — Prompt Versioning

- **Prompt registry** — A central loader selects and validates reusable prompt templates instead of leaving strings scattered through service code. It lives in `backend/app/services/prompt_registry.py`.
- **Prompt family** — Related prompt versions share their own active selection, allowing answer prompts and future judge prompts to evolve independently. The `answer` family lives in `backend/config/prompts.yaml`.
- **Fully qualified prompt version** — A name such as `answer.v1` identifies both the prompt's purpose and exact revision. It is returned by `generate_answer()` and exposed in chat and answer-evaluation responses.
- **Template variable validation** — Startup checks ensure every prompt declares and contains the inputs needed at render time. It lives in `load_prompt_registry()` in `backend/app/services/prompt_registry.py`.
- **Safe YAML loading** — `yaml.safe_load()` reads configuration without constructing arbitrary Python objects from YAML tags. It lives in `load_prompt_registry()`.
- **Restart-based caching** — Loading prompts once makes every request in a running deployment use consistent configuration; edits take effect after restart. It is implemented by `load_prompt_registry()` with `lru_cache`.
- **Rollback** — Keeping inactive versions allows an earlier known prompt to be restored by changing only `active_version`. Retained versions live under each family's `versions` mapping in `backend/config/prompts.yaml`.

## Phase 5 — Golden Evaluation Dataset

- **Golden dataset** — A reviewed set of questions with expected answers provides a stable quality benchmark across pipeline changes. It lives in `eval/golden_dataset.jsonl`.
- **Evaluation fixture** — A fixed, publishable source document makes evaluation reproducible and keeps expected page evidence stable. The three synthetic PDFs live in `eval/fixtures/`.
- **Factual case** — A question tests direct retrieval of a stated fact, identifier, table value, or paraphrased detail. These records use `category: factual` in the golden dataset.
- **Synthesis case** — A question requires combining evidence, often from multiple pages, rather than copying one isolated sentence. These records use `category: synthesis`.
- **Unanswerable case** — A plausible question whose answer is absent tests whether the system abstains instead of inventing information. These records use `category: unanswerable`, `answerable: false`, and an empty `source_pages` list.
- **Page-grounded reference** — `source_pages` records the 1-indexed PDF pages required to support an expected answer. Fixture and page invariants are checked in `backend/tests/test_golden_dataset.py`.
- **Corpus balance** — Equal per-document category counts prevent one document structure from dominating aggregate results. The corpus contains 50 cases per PDF and 150 total.

## Phase 6 — Offline Faithfulness Evaluation

- **Faithfulness** — A generated answer is faithful when every factual claim is supported by its retrieved context, regardless of whether it fully answers the question. It is judged by `judge_faithfulness()` in `backend/app/services/faithfulness_service.py`.
- **LLM-as-judge** — A separate instruction-following model evaluates generated output using a strict rubric when deterministic string checks cannot measure semantic support. The selected model comes from `HF_JUDGE_MODEL`.
- **Judge JSON contract** — Requiring `score`, `verdict`, and `reason` turns model output into validated data rather than free-form prose. Validation lives in `parse_judgment()`.
- **Parse-only retry** — One retry repairs malformed judge JSON, while low scores and provider failures are never retried. The boundary lives in `judge_faithfulness()`.
- **In-process API evaluation** — FastAPI `TestClient` exercises real upload and chat routes without starting a separate web server. The orchestration lives in `eval/run_eval.py`.
- **Retrieved-page recall** — The fraction of expected evidence pages represented among returned sources measures retrieval coverage separately from answer faithfulness. It is calculated by `calculate_page_recall()`.
- **Abstention error** — Refusing an answerable question is safe but unhelpful, so it is recorded separately from hallucinating an answer to an unanswerable question. Both flags are produced by `evaluate_case()`.
- **Durable checkpoint** — Appending and syncing each JSONL result preserves completed cases when a later provider call fails. Checkpoint writing lives in `append_result()` and `write_summary()`.
- **Prompt-version traceability** — Saving both answer and judge prompt versions makes an evaluation result reproducible across prompt changes. These fields are stored in every completed result.

- **Structured output** — Supplying a strict JSON Schema through `response_format` constrains the judge at generation time instead of relying only on prompt instructions. The schema lives in `JUDGE_RESPONSE_FORMAT` in `backend/app/services/faithfulness_service.py`.
- **Provider-capability error** — A provider that rejects structured output is a configuration incompatibility, so it fails immediately instead of consuming a malformed-output retry. Detection lives in `_is_structured_output_capability_error()`.
- **Safe raw-response logging** — Logging only invalid message content with escaped representation exposes formatting errors without recording the token, request, or complete provider response. It lives in `judge_faithfulness()`.
- **Layered schema validation** — Provider-compatible grammar guarantees the basic JSON shape, while local validation enforces constraints that the provider cannot compile. Both layers live in `JUDGE_RESPONSE_FORMAT` and `parse_judgment()`.
- **Provider pinning** — Choosing one explicit inference backend removes capability variance caused by automatic routing and makes evaluation runs more comparable. The required `HF_JUDGE_PROVIDER` setting is used by `get_judge_client()` and set to `nscale` in `.github/workflows/eval.yml`.
- **Capability preflight** — Checking live provider metadata and one real schema response before corpus work catches advertised or actual structured-output incompatibility early. It lives in `verify_structured_output_metadata()` and `run_judge_preflight()`.
- **Evaluation-series break** — Changing the judge model can shift scores independently of RAG quality, so results after the switch require a new baseline when the old judge never completed a representative calibration run. The decision is documented in `README.md` and `eval/README.md`.

## Phase 7 — CI and Manual Quality Evaluation

- **Balanced evaluation sample** — Taking the same number of cases from every fixture/category combination prevents an optional local smoke test from overrepresenting one document or question type. It lives in `filter_records()` in `eval/run_eval.py`.
- **Quality gate** — A deterministic policy converts evaluation output into pass/fail only after checking completion, errors, and the configured threshold. It lives in `check_quality()` in `eval/check_quality_gate.py` and `eval/eval_config.yaml`.
- **Provisional threshold** — An initial boundary can wire CI before a baseline exists, but must be recalibrated from a full run and score distribution. The current `0.80` minimum lives in `eval/eval_config.yaml`.
- **Secret-free PR gate** — Pull requests run deterministic tests and builds without external API calls, so provider outages and exhausted credits cannot block code validation. It lives in the `checks` job in `.github/workflows/eval.yml`.
- **Workflow artifact** — Persisted results make a failed quality run inspectable after its runner stops. The unconditional upload step lives in `.github/workflows/eval.yml`.
- **Manual dispatch** — A user-triggered workflow runs the full external-model benchmark without charging that cost to every pull request. It is configured by `workflow_dispatch` in `.github/workflows/eval.yml`.
- **External-service isolation** — Keeping provider-dependent evaluation outside required PR checks prevents billing limits or capability drift from looking like code regressions. The boundary is the manual-only `evaluation` job in `.github/workflows/eval.yml`.

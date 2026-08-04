# PDF RAG Evaluation Corpus

A small, fully original, license-safe benchmark for evaluating a PDF RAG pipeline
(ChromaDB + hybrid vector/BM25 retrieval + RRF + cross-encoder reranking + LLM
generation). Everything in this corpus — companies, people, places, incidents,
numbers, and IDs — is fictional. No real organizations, individuals, or copyrighted
material were used or reproduced.

## Contents

| File | Description |
|---|---|
| `pdf1_expedition_log.pdf` | Narrative document (10 pages) |
| `pdf2_api_reference.pdf` | Technical/reference document (10 pages) |
| `pdf3_annual_report.pdf` | Structured/mixed document (10 pages) |
| `golden_dataset.jsonl` | 150 evaluation cases (50 per PDF) |
| `README.md` | This file |

## The Documents

### 1. `pdf1_expedition_log.pdf` — *Expedition MC-114 Field Log and Incident Report*
A chronological narrative report from a fictional oceanographic research institute
(Thornbury Oceanographic Institute) documenting a twelve-day deep-sea expedition,
including a day-by-day log, an equipment-loss incident investigation, scientific
findings (a newly "discovered" species), and a sample/equipment inventory.
Each of the 10 pages corresponds to exactly one titled section (Sections 1–9 plus
a title/executive-summary page), which makes page-level source attribution
unambiguous. It contains named personnel with personnel IDs, dive/sample IDs
(e.g. `SMT-0043`), an incident code (`INC-2024-0117`), dates, coordinates-adjacent
detail, and several facts that are only fully explained by combining two different
sections (e.g. the incident root-cause analysis on page 7 depends on a maintenance
log entry introduced on page 5).

### 2. `pdf2_api_reference.pdf` — *Meridian Storage API Reference v3.2*
A fictional cloud object-storage API reference manual with a table of contents,
numbered sections, endpoint tables, configuration/parameter tables, a 12-row error
code table, rate-limit/quota tables, and a migration/deprecation section. Designed
to stress-test exact-match (BM25-style) retrieval of identifiers such as error
codes (`MCS-4403`), limits (`L-01` … `L-07`), and endpoint paths, alongside
semantic questions about behavior (e.g. what happens when a customer-managed
encryption key is revoked).

### 3. `pdf3_annual_report.pdf` — *Northbridge Public Library System FY24 Annual Report*
A fictional public library system's annual report with a section hierarchy,
multiple data tables (branch network, circulation by material type, program
categories, digital platform usage, budget, staffing, deferred maintenance), a
"chart described in text" (five-year circulation trend), and a strategic-plan
progress section that explicitly reconciles current performance against targets
and pacing set on a different page. Contains a few numbers that only make sense
when read together (e.g. the executive summary's circulation figure differs from
the detailed table's total by a stated reconciling amount — this is intentional
and is tested directly in the synthesis questions).

All three documents use internally consistent facts, dates, and figures — cross-references
between sections point to real content elsewhere in the same document, and there
are no unintended contradictions.

## The Evaluation Dataset (`golden_dataset.jsonl`)

150 JSONL records, 50 per source PDF, in the following schema:

```json
{
  "id": "EXP-001",
  "fixture": "pdf1_expedition_log",
  "category": "factual",
  "question": "What is the Vessel Registry No. of the RV Marana Current?",
  "expected_answer": "TC-4471",
  "source_pages": [1, 3],
  "answerable": true
}
```

- `fixture` — which source PDF the question targets (`pdf1_expedition_log`,
  `pdf2_api_reference`, or `pdf3_annual_report`), matching the PDF filename
  without extension.
- `category` — one of `factual`, `synthesis`, or `unanswerable`.
- `source_pages` — every page (1-indexed) required to answer the question.
  Empty for unanswerable questions.
- `answerable` — `false` only for the deliberately unanswerable questions, in
  which case `expected_answer` is always the literal string
  `"The document does not contain this information."`

### Category breakdown (per PDF, ×3 PDFs = 150 total)

| Category | Count/PDF | Purpose |
|---|---|---|
| `factual` | 30 | Single-section lookups: exact IDs/codes (BM25-friendly), paraphrased/semantic phrasings, and table-based numeric lookups. |
| `synthesis` | 10 | Require combining information from two (occasionally three) different pages/sections — e.g. reconciling two stated totals, tracing a root cause across a maintenance log and an incident report, or comparing a current-year figure against a target set elsewhere. |
| `unanswerable` | 10 | Plausible-sounding questions about details the document never states (e.g. manufacturer names, insurance details, satisfaction ratings). These test whether the pipeline correctly abstains instead of hallucinating. |

### What each category is designed to stress

- **Exact keyword / BM25 retrieval**: identifier- and code-heavy questions
  (`INC-2024-0117`, `MCS-4403`, `CAP-2023-11`, `SRC-2024`, part-limit codes like
  `L-06`, personnel IDs like `TOI-P-3390`).
- **Semantic / paraphrase retrieval**: questions that describe a concept without
  using the document's exact wording (e.g. asking about "the connection point
  between the tether and the ROV frame" rather than quoting "coupling J-12"
  directly, or asking what a storage class "means" for retrieval speed rather
  than naming it).
- **Table comprehension**: several factual and most numerical-reasoning questions
  require reading a specific row/column out of a rendered table rather than
  prose (e.g. quota tables, circulation-by-branch tables, sample-count tables).
- **Multi-chunk / multi-section synthesis**: the 10 synthesis questions per PDF
  are answerable only by retrieving and combining content from more than one
  page; single-page retrieval will produce an incomplete answer.
- **Numerical reasoning**: several factual and synthesis questions require
  computing a difference, percentage, or ratio from numbers stated on one or
  more pages (e.g. the sample-target overage, the circulation reconciliation,
  the FY24-vs-FY23 percentage changes).
- **Deliberate unanswerability**: the 10 unanswerable questions per PDF are
  designed to sound like natural extensions of nearby content (so a retriever
  will likely surface *related* — but not sufficient — chunks), testing whether
  the generation step correctly declines rather than fabricating an answer from
  adjacent context.

## Suggested Usage

1. Ingest all three PDFs into your chunking + embedding + ChromaDB pipeline.
2. Run each of the 150 questions through your hybrid retrieval → RRF →
   cross-encoder rerank → generation pipeline.
3. Score against `expected_answer`:
   - For `factual`/`synthesis` cases, check whether the generated answer
     contains the key facts in `expected_answer` and whether the retrieved
     chunks/pages overlap with `source_pages` (useful for measuring retrieval
     recall separately from generation quality).
   - For `unanswerable` cases, check whether the system abstains (or otherwise
     signals low confidence) rather than producing a fabricated answer.
4. Break down scores by `category` and by `fixture` to see whether your pipeline
   is weaker on a particular document structure (narrative vs. reference vs.
   structured/tabular) or a particular question type (exact-match vs. semantic
   vs. multi-hop vs. abstention).

For an optional balanced local smoke test, run
`python eval/run_eval.py --cases-per-group 2` from the repository root. Pull
requests do not execute this command because external answer and judge calls
consume provider credits. PRs run only backend tests and the frontend build.

Run the complete 150-case quality evaluation manually from **Actions > RAG
quality gate > Run workflow**. The manual job requires `HF_TOKEN`, requires a
complete error-free run, and applies the provisional mean-faithfulness threshold
of `0.80` from `eval_config.yaml`. Review that threshold after the first completed
baseline and its per-question score distribution are available.

The current baseline series uses `Qwen/Qwen3-14B` through `nscale`. It is a clean
break from incomplete Qwen2.5 provider experiments, not a calibrated continuation.
Before fixture upload, the runner checks live structured-output metadata and makes
one non-retried schema-conformance call so an incompatible provider fails early.
Provider capabilities are external and may change; a manual run can therefore
fail preflight even when repository tests and the frontend build are healthy.

## Licensing / Safety Note

All entities, names, numbers, and events in these documents are invented for
benchmarking purposes and do not describe any real company, person, incident,
or product. The corpus is safe to publish in a public repository.

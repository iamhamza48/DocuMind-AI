import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
DATASET_PATH = REPO_ROOT / "eval" / "golden_dataset.jsonl"
FIXTURES_DIR = REPO_ROOT / "eval" / "fixtures"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval" / "results"

# The evaluator imports production services, but it must work from any cwd.
sys.path.insert(0, str(BACKEND_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Run the golden RAG evaluation")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N matches")
    parser.add_argument("--fixture", help="Filter by fixture filename stem")
    parser.add_argument(
        "--category",
        choices=["factual", "synthesis", "unanswerable"]
    )
    parser.add_argument(
        "--cases-per-group",
        type=int,
        help="Take N cases from every fixture/category combination"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


def load_records(path: Path = DATASET_PATH) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def filter_records(
    records: list[dict],
    fixture: str | None,
    category: str | None,
    limit: int | None,
    cases_per_group: int | None = None
) -> list[dict]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    if cases_per_group is not None and cases_per_group < 1:
        raise ValueError("--cases-per-group must be at least 1")

    selected = [
        record for record in records
        if (fixture is None or record["fixture"] == fixture)
        and (category is None or record["category"] == category)
    ]
    if cases_per_group:
        grouped = {}
        # Stable selection makes the same PR evaluate the same benchmark cases.
        for record in selected:
            key = (record["fixture"], record["category"])
            grouped.setdefault(key, []).append(record)
        too_small = [key for key, rows in grouped.items() if len(rows) < cases_per_group]
        if too_small:
            raise ValueError(f"Not enough cases in groups: {too_small}")
        selected = [
            record
            for rows in grouped.values()
            for record in rows[:cases_per_group]
        ]
    return selected[:limit] if limit else selected


def upload_fixtures(client, records: list[dict]) -> dict[str, str]:
    document_ids = {}
    for fixture in dict.fromkeys(record["fixture"] for record in records):
        fixture_path = FIXTURES_DIR / f"{fixture}.pdf"
        if not fixture_path.is_file():
            raise FileNotFoundError(f"Missing fixture: {fixture_path}")
        print(f"Uploading fixture {fixture_path.name}...", flush=True)
        with fixture_path.open("rb") as pdf_file:
            response = client.post(
                "/documents/upload",
                files={"file": (fixture_path.name, pdf_file, "application/pdf")}
            )
        response.raise_for_status()
        document_ids[fixture] = response.json()["document_id"]
    return document_ids


def build_judge_context(sources: list[dict]) -> str:
    return "\n\n".join(
        f"[{source['source_tag']}] File: {source['file_name']}, "
        f"Page: {source['page_number']}\n{source['chunk_text']}"
        for source in sources
    )


def is_abstention(answer: str) -> bool:
    # Import here to avoid importing app.* modules at module import time
    # (which can perform heavy or environment-specific initialization).
    from app.services.citation_service import (
        CITATION_FAILURE_RESPONSE,
        NOT_FOUND_RESPONSE
    )
    return answer.strip() in {NOT_FOUND_RESPONSE, CITATION_FAILURE_RESPONSE}


def calculate_page_recall(expected: list[int], retrieved: list[int]):
    if not expected:
        return None
    return round(len(set(expected) & set(retrieved)) / len(set(expected)), 4)


def evaluate_case(
    client,
    record: dict,
    document_id: str,
    judge: Callable
) -> dict:
    answer_started = time.perf_counter()
    response = client.post(
        "/chat/ask",
        json={
            "document_id": document_id,
            "question": record["question"]
        }
    )
    response.raise_for_status()
    answer_latency = time.perf_counter() - answer_started
    chat_result = response.json()

    sources = chat_result["sources"]
    retrieved_pages = list(dict.fromkeys(
        source["page_number"] for source in sources
    ))
    judge_started = time.perf_counter()
    judgment = judge(
        question=record["question"],
        answer=chat_result["answer"],
        context=build_judge_context(sources)
    )
    judge_latency = time.perf_counter() - judge_started
    abstained = is_abstention(chat_result["answer"])

    return {
        "status": "completed",
        "id": record["id"],
        "fixture": record["fixture"],
        "category": record["category"],
        "question": record["question"],
        "expected_answer": record["expected_answer"],
        "expected_pages": record["source_pages"],
        "answerable": record["answerable"],
        "answer": chat_result["answer"],
        "retrieved_pages": retrieved_pages,
        "retrieved_page_recall": calculate_page_recall(
            record["source_pages"], retrieved_pages
        ),
        "citation_valid": chat_result["citation_validation"]["valid"],
        "citation_validation": chat_result["citation_validation"],
        "answerable_abstention_error": record["answerable"] and abstained,
        "unanswerable_hallucination_error": not record["answerable"] and not abstained,
        "faithfulness": judgment.to_dict(),
        "answer_prompt_version": chat_result["prompt_version"],
        "judge_prompt_version": judgment.prompt_version,
        "reranker_applied": chat_result["reranker_applied"],
        "answer_latency_ms": round(answer_latency * 1000, 2),
        "judge_latency_ms": round(judge_latency * 1000, 2),
        "total_latency_ms": round((answer_latency + judge_latency) * 1000, 2),
        "retrieved_sources": sources
    }


def create_output_paths(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    results_path = output_dir / f"{run_id}_results.jsonl"
    partial_path = output_dir / f"{run_id}_summary.partial.json"
    final_path = output_dir / f"{run_id}_summary.json"
    results_path.touch(exist_ok=False)
    return run_id, results_path, partial_path, final_path


def append_result(path: Path, result: dict):
    # Closing and syncing each row preserves prior work after abrupt failure.
    with path.open("a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
        output_file.flush()
        os.fsync(output_file.fileno())


def _average(values: list[float]):
    return round(sum(values) / len(values), 4) if values else None


def build_summary(
    run_id: str,
    status: str,
    total_cases: int,
    results: list[dict],
    metadata: dict,
    error: str | None = None
) -> dict:
    completed = [result for result in results if result["status"] == "completed"]
    scores = [result["faithfulness"]["score"] for result in completed]
    page_recalls = [
        result["retrieved_page_recall"] for result in completed
        if result["retrieved_page_recall"] is not None
    ]
    return {
        "run_id": run_id,
        "status": status,
        "started_at": metadata["started_at"],
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_cases": total_cases,
        "processed_cases": len(results),
        "completed_cases": len(completed),
        "error_cases": len(results) - len(completed),
        "mean_faithfulness": _average(scores),
        "faithfulness_pass_rate": _average([
            1.0 if result["faithfulness"]["verdict"] == "supported" else 0.0
            for result in completed
        ]),
        "citation_valid_rate": _average([
            1.0 if result["citation_valid"] else 0.0 for result in completed
        ]),
        "mean_retrieved_page_recall": _average(page_recalls),
        "answerable_abstention_errors": sum(
            result["answerable_abstention_error"] for result in completed
        ),
        "unanswerable_hallucination_errors": sum(
            result["unanswerable_hallucination_error"] for result in completed
        ),
        "mean_total_latency_ms": _average([
            result["total_latency_ms"] for result in completed
        ]),
        "answer_prompt_versions": sorted({
            result["answer_prompt_version"] for result in completed
        }),
        "judge_prompt_versions": sorted({
            result["judge_prompt_version"] for result in completed
        }),
        "metadata": metadata,
        "error": error
    }


def write_summary(path: Path, summary: dict):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, ensure_ascii=False)
        output_file.flush()
        os.fsync(output_file.fileno())
    os.replace(temporary_path, path)


def build_error_result(record: dict, error: Exception) -> dict:
    return {
        "status": "error",
        "id": record["id"],
        "fixture": record["fixture"],
        "category": record["category"],
        "question": record["question"],
        "error_type": type(error).__name__,
        "error": str(error),
        "recorded_at": datetime.now(timezone.utc).isoformat()
    }


def run_evaluation(
    client,
    records: list[dict],
    judge: Callable,
    output_dir: Path,
    metadata: dict
) -> dict:
    run_id, results_path, partial_path, final_path = create_output_paths(output_dir)
    metadata = {
        **metadata,
        "dataset": str(DATASET_PATH),
        "results_file": str(results_path)
    }
    results = []
    write_summary(
        partial_path,
        build_summary(run_id, "running", len(records), results, metadata)
    )

    try:
        document_ids = upload_fixtures(client, records)
    except Exception as error:
        summary = build_summary(
            run_id, "failed", len(records), results, metadata, str(error)
        )
        write_summary(partial_path, summary)
        return {
            "success": False,
            "summary": summary,
            "summary_path": partial_path,
            "results_path": results_path
        }

    metadata["document_ids"] = document_ids
    for index, record in enumerate(records, start=1):
        print(f"[{index}/{len(records)}] Evaluating {record['id']}...", flush=True)
        try:
            result = evaluate_case(
                client=client,
                record=record,
                document_id=document_ids[record["fixture"]],
                judge=judge
            )
        except Exception as error:
            result = build_error_result(record, error)
            append_result(results_path, result)
            results.append(result)
            summary = build_summary(
                run_id, "failed", len(records), results, metadata, str(error)
            )
            write_summary(partial_path, summary)
            print(f"Stopped after {record['id']}: {error}", flush=True)
            return {
                "success": False,
                "summary": summary,
                "summary_path": partial_path,
                "results_path": results_path
            }

        append_result(results_path, result)
        results.append(result)
        write_summary(
            partial_path,
            build_summary(run_id, "running", len(records), results, metadata)
        )
        print(
            f"[{index}/{len(records)}] {record['id']} "
            f"faithfulness={result['faithfulness']['score']:.4f}",
            flush=True
        )

    summary = build_summary(run_id, "completed", len(records), results, metadata)
    write_summary(final_path, summary)
    partial_path.unlink(missing_ok=True)
    return {
        "success": True,
        "summary": summary,
        "summary_path": final_path,
        "results_path": results_path
    }


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    records = filter_records(
        load_records(),
        fixture=args.fixture,
        category=args.category,
        limit=args.limit,
        cases_per_group=args.cases_per_group
    )
    if not records:
        print("No golden dataset records matched the filters.", file=sys.stderr)
        return 2

    # Existing storage settings are relative to the backend deployment root.
    os.chdir(BACKEND_ROOT)
    from app.core.config import settings
    from app.services.faithfulness_service import (
        JudgeConfigurationError,
        judge_faithfulness,
        require_judge_model,
        require_judge_provider,
        run_judge_preflight
    )

    try:
        judge_model = require_judge_model()
        judge_provider = require_judge_provider()
    except JudgeConfigurationError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    print(
        f"Checking judge preflight for {judge_model} on {judge_provider}...",
        flush=True
    )
    try:
        judge_preflight = run_judge_preflight()
    except Exception as error:
        print(f"Judge preflight failed: {error}", file=sys.stderr)
        return 1
    print("Judge preflight passed.", flush=True)

    from fastapi.testclient import TestClient
    from app.main import app
    metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": judge_model,
        "judge_provider": judge_provider,
        "judge_preflight": judge_preflight,
        "answer_model": settings.HF_LLM_MODEL,
        "embedding_model": settings.HF_EMBEDDING_MODEL,
        "reranker_model": settings.HF_RERANKER_MODEL,
        "filters": {
            "limit": args.limit,
            "fixture": args.fixture,
            "category": args.category,
            "cases_per_group": args.cases_per_group
        }
    }

    with TestClient(app) as client:
        outcome = run_evaluation(
            client=client,
            records=records,
            judge=judge_faithfulness,
            output_dir=output_dir,
            metadata=metadata
        )

    print(f"Results: {outcome.get('results_path', 'none')}")
    print(f"Summary: {outcome['summary_path']}")
    print(f"Mean faithfulness: {outcome['summary']['mean_faithfulness']}")
    return 0 if outcome["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

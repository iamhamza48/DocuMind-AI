import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from eval import run_eval
from app.api import routes_chat, routes_documents
from app.core.config import settings
from app.main import app
from app.services.faithfulness_service import FaithfulnessJudgment
from app.services.llm_service import GeneratedAnswer
from app.services.reranker_service import RerankResult


def fake_embedded_chunks(chunks):
    # Fixed vectors keep this orchestration test independent of Hugging Face.
    return [
        {
            "chunk_index": index,
            "page_number": chunk["page_number"],
            "chunk_text": chunk["chunk_text"],
            "embedding": [0.1, 0.2]
        }
        for index, chunk in enumerate(chunks)
    ]


def fake_retrieval():
    return RerankResult(chunks=[{
        "chunk_id": "test-chunk",
        "chunk_text": "The vessel registry number is TC-4471.",
        "document_id": "test-document",
        "file_name": "pdf1_expedition_log.pdf",
        "page_number": 1,
        "chunk_index": 0,
        "distance": 0.1,
        "bm25_score": 1.0,
        "vector_rank": 1,
        "bm25_rank": 1,
        "rrf_score": 0.03,
        "reranker_score": 0.9,
        "reranker_rank": 1
    }], applied=True)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeEvaluationClient:
    def post(self, path, **kwargs):
        if path == "/documents/upload":
            return FakeResponse({"document_id": "document-1"})
        return FakeResponse({
            "answer": "Supported answer [S1].",
            "prompt_version": "answer.v1",
            "reranker_applied": True,
            "citation_validation": {
                "valid": True,
                "cited_tags": ["S1"],
                "invalid_tags": [],
                "uncited_claims": []
            },
            "sources": [{
                "source_tag": "S1",
                "file_name": "pdf1_expedition_log.pdf",
                "page_number": 1,
                "chunk_text": "Supported answer"
            }]
        })


class OfflineEvaluationRunnerTests(unittest.TestCase):
    def test_filters_are_applied_before_the_limit(self):
        selected = run_eval.filter_records(
            run_eval.load_records(),
            fixture="pdf2_api_reference",
            category="synthesis",
            limit=3
        )

        self.assertEqual(["API-031", "API-032", "API-033"], [
            record["id"] for record in selected
        ])

    def test_balanced_selector_takes_two_from_every_fixture_category(self):
        selected = run_eval.filter_records(
            run_eval.load_records(),
            fixture=None,
            category=None,
            limit=None,
            cases_per_group=2
        )
        group_counts = Counter(
            (record["fixture"], record["category"]) for record in selected
        )

        self.assertEqual(18, len(selected))
        self.assertEqual(9, len(group_counts))
        self.assertEqual({2}, set(group_counts.values()))

    def test_one_case_uses_real_routes_with_mocked_external_models(self):
        record = run_eval.load_records()[0]
        judge = Mock(return_value=FaithfulnessJudgment(
            1.0, "supported", "Every claim is supported.", "faithfulness_judge.v2"
        ))
        generation = GeneratedAnswer(
            "The vessel registry number is TC-4471 [S1].",
            "answer.v1"
        )

        with tempfile.TemporaryDirectory() as temporary_directory, patch.object(
            settings, "UPLOAD_DIR", str(Path(temporary_directory) / "uploads")
        ), patch.object(
            routes_documents,
            "create_embeddings_for_chunks",
            side_effect=fake_embedded_chunks
        ) as fixture_embeddings, patch.object(
            routes_documents,
            "store_chunks_in_vector_db",
            return_value={"stored_chunk_count": 1, "collection_name": "test"}
        ), patch.object(
            routes_documents, "get_collection_count", return_value=1
        ), patch.object(
            routes_chat, "get_document_chunk_count", return_value=1
        ), patch.object(
            routes_chat, "create_embedding", return_value=[0.1, 0.2]
        ) as question_embedding, patch.object(
            routes_chat, "search_reranked_chunks", return_value=fake_retrieval()
        ), patch.object(
            routes_chat, "generate_answer", return_value=generation
        ) as answer_model:
            with TestClient(app) as client:
                outcome = run_eval.run_evaluation(
                    client=client,
                    records=[record],
                    judge=judge,
                    output_dir=Path(temporary_directory) / "results",
                    metadata={"started_at": "2026-08-03T00:00:00Z"}
                )

            saved = json.loads(
                outcome["results_path"].read_text(encoding="utf-8").strip()
            )

        self.assertTrue(outcome["success"])
        self.assertEqual(1.0, saved["faithfulness"]["score"])
        self.assertEqual(0.5, saved["retrieved_page_recall"])
        self.assertTrue(saved["citation_valid"])
        fixture_embeddings.assert_called_once()
        question_embedding.assert_called_once()
        answer_model.assert_called_once()
        judge.assert_called_once()

    def test_provider_failure_preserves_completed_rows_and_partial_summary(self):
        records = run_eval.load_records()[:2]
        judge = Mock(side_effect=[
            FaithfulnessJudgment(
                1.0, "supported", "Supported.", "faithfulness_judge.v2"
            ),
            RuntimeError("rate limited")
        ])

        with tempfile.TemporaryDirectory() as temporary_directory:
            outcome = run_eval.run_evaluation(
                client=FakeEvaluationClient(),
                records=records,
                judge=judge,
                output_dir=Path(temporary_directory),
                metadata={"started_at": "2026-08-03T00:00:00Z"}
            )
            rows = [
                json.loads(line)
                for line in outcome["results_path"].read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

            self.assertFalse(outcome["success"])
            self.assertEqual(["completed", "error"], [row["status"] for row in rows])
            self.assertEqual(1, outcome["summary"]["completed_cases"])
            self.assertEqual(1, outcome["summary"]["error_cases"])
            self.assertTrue(outcome["summary_path"].name.endswith(".partial.json"))
            self.assertTrue(outcome["summary_path"].is_file())

        self.assertEqual(2, judge.call_count)


if __name__ == "__main__":
    unittest.main()

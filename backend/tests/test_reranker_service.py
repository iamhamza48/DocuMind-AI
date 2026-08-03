import sys
import types
import unittest
from unittest.mock import Mock, patch

from app.core.config import settings
from app.services import reranker_service


def make_candidate(index: int) -> dict:
    return {
        "chunk_id": f"chunk-{index}",
        "chunk_text": f"passage {index}",
        "document_id": "doc-1",
        "file_name": "guide.pdf",
        "page_number": index,
        "chunk_index": index,
        "distance": 0.1 * index,
        "bm25_score": float(index),
        "vector_rank": index,
        "bm25_rank": index,
        "rrf_score": 0.01 * index
    }


class RerankerServiceTests(unittest.TestCase):
    def tearDown(self):
        reranker_service._load_reranker.cache_clear()

    def test_model_is_loaded_only_once(self):
        model = object()
        cross_encoder = Mock(return_value=model)
        fake_module = types.ModuleType("sentence_transformers")
        fake_module.CrossEncoder = cross_encoder

        with patch.dict(sys.modules, {"sentence_transformers": fake_module}):
            reranker_service._load_reranker.cache_clear()
            first = reranker_service.get_reranker_model()
            second = reranker_service.get_reranker_model()

        self.assertIs(first, second)
        cross_encoder.assert_called_once_with(settings.HF_RERANKER_MODEL)

    def test_model_load_failure_is_cached(self):
        cross_encoder = Mock(side_effect=OSError("download failed"))
        fake_module = types.ModuleType("sentence_transformers")
        fake_module.CrossEncoder = cross_encoder

        with patch.dict(sys.modules, {"sentence_transformers": fake_module}):
            reranker_service._load_reranker.cache_clear()

            with self.assertRaises(RuntimeError):
                reranker_service.get_reranker_model()
            with self.assertRaises(RuntimeError):
                reranker_service.get_reranker_model()

        cross_encoder.assert_called_once_with(settings.HF_RERANKER_MODEL)

    def test_reranks_one_batch_and_preserves_hybrid_metadata(self):
        candidates = [make_candidate(index) for index in range(1, 4)]
        model = Mock()
        model.predict.return_value = [0.1, 0.9, 0.2]

        with patch.object(
            reranker_service,
            "get_reranker_model",
            return_value=model
        ):
            result = reranker_service.rerank_chunks("question", candidates, 2)

        self.assertTrue(result.applied)
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], ["chunk-2", "chunk-3"])
        self.assertEqual(result.chunks[0]["rrf_score"], candidates[1]["rrf_score"])
        self.assertEqual(result.chunks[0]["reranker_rank"], 1)
        model.predict.assert_called_once()
        self.assertEqual(model.predict.call_args.kwargs["batch_size"], 3)

    def test_inference_failure_falls_back_to_hybrid_order(self):
        candidates = [make_candidate(index) for index in range(1, 4)]

        with patch.object(
            reranker_service,
            "get_reranker_model",
            side_effect=RuntimeError("model unavailable")
        ), self.assertLogs(reranker_service.logger, level="ERROR"):
            result = reranker_service.rerank_chunks("question", candidates, 2)

        self.assertFalse(result.applied)
        self.assertEqual([chunk["chunk_id"] for chunk in result.chunks], ["chunk-1", "chunk-2"])
        self.assertIsNone(result.chunks[0]["reranker_score"])
        self.assertIsNone(result.chunks[0]["reranker_rank"])

    def test_search_uses_configured_candidate_limit(self):
        candidates = [make_candidate(1)]
        expected = reranker_service.RerankResult(candidates, True)

        with patch.object(
            reranker_service,
            "search_hybrid_chunks",
            return_value=candidates
        ) as hybrid, patch.object(
            reranker_service,
            "rerank_chunks",
            return_value=expected
        ) as rerank:
            result = reranker_service.search_reranked_chunks(
                "question", [0.1], "doc-1"
            )

        self.assertEqual(result, expected)
        self.assertEqual(hybrid.call_args.kwargs["top_k"], settings.RERANKER_CANDIDATE_K)
        self.assertEqual(hybrid.call_args.kwargs["candidate_k"], settings.RERANKER_CANDIDATE_K)
        rerank.assert_called_once_with("question", candidates, settings.RERANKER_FINAL_K)


if __name__ == "__main__":
    unittest.main()

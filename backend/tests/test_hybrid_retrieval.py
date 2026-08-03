import unittest
from unittest.mock import patch

from app.services import bm25_service
from app.services.hybrid_retrieval_service import reciprocal_rank_fusion


def make_chunk(chunk_id: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "chunk_text": text,
        "document_id": "doc-1",
        "file_name": "guide.pdf",
        "page_number": 1,
        "chunk_index": int(chunk_id[-1])
    }


class BM25ServiceTests(unittest.TestCase):
    def test_tokenizer_normalizes_case_and_punctuation(self):
        self.assertEqual(
            bm25_service.tokenize_text("Hybrid Search, SEARCH!"),
            ["hybrid", "search", "search"]
        )

    def test_keyword_search_returns_matching_chunk(self):
        chunks = [
            make_chunk("chunk-1", "ordinary introduction text"),
            make_chunk("chunk-2", "invoice code ZX900 payment details"),
            make_chunk("chunk-3", "general conclusion text")
        ]

        with patch.object(
            bm25_service,
            "get_chunks_by_document",
            return_value=chunks
        ):
            bm25_service.invalidate_bm25_index("doc-1")
            results = bm25_service.search_bm25_chunks(
                question="Where is invoice ZX900?",
                document_id="doc-1"
            )

        self.assertEqual(results[0]["chunk_id"], "chunk-2")
        self.assertGreater(results[0]["bm25_score"], 0)

    def test_keyword_match_survives_negative_tiny_corpus_score(self):
        chunks = [make_chunk("chunk-1", "unique invoice identifier")]

        with patch.object(
            bm25_service,
            "get_chunks_by_document",
            return_value=chunks
        ):
            bm25_service.invalidate_bm25_index("tiny-doc")
            results = bm25_service.search_bm25_chunks(
                question="invoice",
                document_id="tiny-doc"
            )

        self.assertEqual(results[0]["chunk_id"], "chunk-1")


class RRFTests(unittest.TestCase):
    def test_chunk_found_by_both_retrievers_ranks_first(self):
        vector_results = [
            {**make_chunk("chunk-1", "semantic"), "distance": 0.1},
            {**make_chunk("chunk-2", "shared"), "distance": 0.2}
        ]
        bm25_results = [
            {**make_chunk("chunk-2", "shared"), "bm25_score": 2.0},
            {**make_chunk("chunk-3", "keyword"), "bm25_score": 1.0}
        ]

        results = reciprocal_rank_fusion(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=3
        )

        self.assertEqual(results[0]["chunk_id"], "chunk-2")
        self.assertEqual(results[0]["vector_rank"], 2)
        self.assertEqual(results[0]["bm25_rank"], 1)


if __name__ == "__main__":
    unittest.main()

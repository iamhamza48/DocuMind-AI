import unittest
from unittest.mock import patch

from app.services import vector_store_service


class VectorStoreServiceTests(unittest.TestCase):
    def test_similarity_search_filters_inside_chroma_query(self):
        chroma_response = {
            "ids": [["doc-1_chunk_0"]],
            "documents": [["selected document text"]],
            "metadatas": [[{
                "document_id": "doc-1",
                "file_name": "selected.pdf",
                "page_number": 1,
                "chunk_index": 0
            }]],
            "distances": [[0.25]]
        }

        with patch.object(
            vector_store_service.collection,
            "query",
            return_value=chroma_response
        ) as query:
            results = vector_store_service.search_similar_chunks(
                question_embedding=[0.1, 0.2],
                document_id="doc-1",
                top_k=3
            )

        self.assertEqual(
            query.call_args.kwargs["where"],
            {"document_id": "doc-1"}
        )
        self.assertEqual(results[0]["chunk_id"], "doc-1_chunk_0")


if __name__ == "__main__":
    unittest.main()

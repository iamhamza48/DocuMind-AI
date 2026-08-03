import unittest

from app.services.citation_service import (
    CITATION_FAILURE_RESPONSE,
    NOT_FOUND_RESPONSE,
    enforce_citations,
    label_source_chunks,
    validate_citations
)


class CitationServiceTests(unittest.TestCase):
    def setUp(self):
        self.original_chunks = [
            {"chunk_id": "a", "chunk_text": "First passage"},
            {"chunk_id": "b", "chunk_text": "Second passage"}
        ]
        self.chunks = label_source_chunks(self.original_chunks)

    def test_labels_are_stable_and_do_not_mutate_retrieval_results(self):
        self.assertEqual(["S1", "S2"], [c["source_tag"] for c in self.chunks])
        self.assertNotIn("source_tag", self.original_chunks[0])

    def test_accepts_when_every_substantive_sentence_has_a_valid_tag(self):
        answer = "The first fact is supported [S1]. The second is supported [S2]."

        validation = validate_citations(answer, self.chunks)

        self.assertTrue(validation.valid)
        self.assertEqual(["S1", "S2"], validation.cited_tags)

    def test_rejects_an_invented_source_tag(self):
        validation = validate_citations("This claim uses a fake source [S9].", self.chunks)

        self.assertFalse(validation.valid)
        self.assertEqual(["S9"], validation.invalid_tags)

    def test_rejects_a_substantive_sentence_without_a_citation(self):
        validation = validate_citations("This sentence has no supporting source.", self.chunks)

        self.assertFalse(validation.valid)
        self.assertEqual(1, len(validation.uncited_claims))

    def test_allows_the_exact_safe_abstention_without_a_citation(self):
        validation = validate_citations(NOT_FOUND_RESPONSE, self.chunks)

        self.assertTrue(validation.valid)
        self.assertEqual([], validation.cited_tags)

    def test_enforcement_replaces_a_rejected_answer(self):
        answer = "This unsupported answer should never reach the user."
        validation = validate_citations(answer, self.chunks)

        self.assertEqual(CITATION_FAILURE_RESPONSE, enforce_citations(answer, validation))


if __name__ == "__main__":
    unittest.main()

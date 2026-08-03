import json
import unittest
from collections import Counter
from pathlib import Path

import fitz


EVAL_ROOT = Path(__file__).resolve().parents[2] / "eval"
DATASET_PATH = EVAL_ROOT / "golden_dataset.jsonl"
EXPECTED_FIELDS = {
    "id", "fixture", "category", "question", "expected_answer",
    "source_pages", "answerable"
}
EXPECTED_CATEGORIES = {"factual", "synthesis", "unanswerable"}


class GoldenDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [
            json.loads(line)
            for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.fixtures = {
            path.stem: path for path in (EVAL_ROOT / "fixtures").glob("*.pdf")
        }

    def test_dataset_has_unique_records_and_preserves_schema(self):
        self.assertEqual(150, len(self.records))
        self.assertEqual(150, len({record["id"] for record in self.records}))
        for record in self.records:
            self.assertEqual(EXPECTED_FIELDS, set(record))

    def test_fixture_names_resolve_to_exact_pdf_filenames(self):
        self.assertEqual(3, len(self.fixtures))
        for record in self.records:
            self.assertIn(record["fixture"], self.fixtures)

    def test_categories_keep_the_intended_balance(self):
        counts = Counter(record["category"] for record in self.records)
        self.assertEqual({"factual": 90, "synthesis": 30, "unanswerable": 30}, counts)
        self.assertEqual(EXPECTED_CATEGORIES, set(counts))

    def test_source_pages_exist_and_match_answerability(self):
        page_counts = {
            name: len(fitz.open(path)) for name, path in self.fixtures.items()
        }
        for record in self.records:
            pages = record["source_pages"]
            self.assertEqual(record["answerable"], bool(pages))
            self.assertEqual(record["answerable"], record["category"] != "unanswerable")
            for page in pages:
                self.assertGreaterEqual(page, 1)
                self.assertLessEqual(page, page_counts[record["fixture"]])


if __name__ == "__main__":
    unittest.main()

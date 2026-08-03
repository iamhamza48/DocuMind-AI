import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from eval import check_quality_gate


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = {
            "metric": "mean_faithfulness",
            "minimum": 0.80,
            "require_completed_run": True,
            "maximum_error_cases": 0
        }
        self.summary = {
            "status": "completed",
            "total_cases": 18,
            "completed_cases": 18,
            "error_cases": 0,
            "mean_faithfulness": 0.85
        }

    def test_passing_summary_has_no_failures(self):
        self.assertEqual([], check_quality_gate.check_quality(
            self.summary, self.gate
        ))

    def test_incomplete_error_run_fails_even_with_high_score(self):
        summary = {
            **self.summary,
            "status": "failed",
            "completed_cases": 17,
            "error_cases": 1,
            "mean_faithfulness": 1.0
        }

        failures = check_quality_gate.check_quality(summary, self.gate)

        self.assertEqual(3, len(failures))

    def test_score_below_threshold_fails(self):
        failures = check_quality_gate.check_quality(
            {**self.summary, "mean_faithfulness": 0.79}, self.gate
        )

        self.assertIn("below 0.8000", failures[0])

    def test_latest_summary_ignores_partial_files(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            (results / "001_summary.partial.json").write_text("{}")
            expected = results / "002_summary.json"
            expected.write_text(json.dumps(self.summary))

            self.assertEqual(
                expected,
                check_quality_gate.find_latest_summary(results)
            )

    def test_workflow_matches_the_versioned_evaluation_policy(self):
        config = yaml.safe_load(
            (REPO_ROOT / "eval" / "eval_config.yaml").read_text(encoding="utf-8")
        )
        workflow = (
            REPO_ROOT / ".github" / "workflows" / "eval.yml"
        ).read_text(encoding="utf-8")
        cases = config["pr_evaluation"]["cases_per_fixture_category"]

        self.assertIn(f"--cases-per-group {cases}", workflow)
        self.assertNotIn("pull_request_target", workflow)
        self.assertIn("if: always()", workflow)
        self.assertIn("HF_JUDGE_MODEL: Qwen/Qwen3-14B", workflow)
        self.assertIn("HF_JUDGE_PROVIDER: nscale", workflow)


if __name__ == "__main__":
    unittest.main()

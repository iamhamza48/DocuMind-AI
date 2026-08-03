import unittest
from unittest.mock import Mock, patch

from app.core.config import settings
from app.services import faithfulness_service


def completion_with(content: str):
    completion = Mock()
    completion.choices = [Mock(message=Mock(content=content))]
    return completion


class FaithfulnessServiceTests(unittest.TestCase):
    def tearDown(self):
        faithfulness_service.get_judge_client.cache_clear()

    def test_parses_a_valid_judgment(self):
        judgment = faithfulness_service.parse_judgment(
            '{"score": 0.75, "verdict": "fail", "reason": "One claim is unsupported."}',
            "faithfulness_judge.v1"
        )

        self.assertEqual(0.75, judgment.score)
        self.assertEqual("fail", judgment.verdict)
        self.assertEqual("faithfulness_judge.v1", judgment.prompt_version)

    def test_invalid_json_is_retried_exactly_once(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            completion_with("not json"),
            completion_with('{"score": 1, "verdict": "pass", "reason": "Supported."}')
        ]

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service,
            "get_judge_client",
            return_value=client
        ):
            judgment = faithfulness_service.judge_faithfulness(
                "Question", "Answer [S1].", "[S1] Context"
            )

        self.assertEqual(1.0, judgment.score)
        self.assertEqual(2, client.chat.completions.create.call_count)

    def test_low_valid_score_does_not_trigger_a_retry(self):
        client = Mock()
        client.chat.completions.create.return_value = completion_with(
            '{"score": 0, "verdict": "fail", "reason": "Unsupported."}'
        )

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service,
            "get_judge_client",
            return_value=client
        ):
            judgment = faithfulness_service.judge_faithfulness(
                "Question", "Answer", "Context"
            )

        self.assertEqual(0.0, judgment.score)
        client.chat.completions.create.assert_called_once()

    def test_provider_failure_is_not_retried(self):
        client = Mock()
        client.chat.completions.create.side_effect = RuntimeError("rate limited")

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service,
            "get_judge_client",
            return_value=client
        ), self.assertRaisesRegex(RuntimeError, "rate limited"):
            faithfulness_service.judge_faithfulness(
                "Question", "Answer", "Context"
            )

        client.chat.completions.create.assert_called_once()

    def test_runner_requires_an_explicit_judge_model(self):
        with patch.object(settings, "HF_JUDGE_MODEL", None), self.assertRaisesRegex(
            faithfulness_service.JudgeConfigurationError,
            "HF_JUDGE_MODEL"
        ):
            faithfulness_service.require_judge_model()


if __name__ == "__main__":
    unittest.main()

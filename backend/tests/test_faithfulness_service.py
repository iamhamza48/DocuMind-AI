import unittest
from unittest.mock import Mock, patch

import httpx
from huggingface_hub.utils import HfHubHTTPError

from app.core.config import settings
from app.services import faithfulness_service


def completion_with(content: str):
    completion = Mock()
    completion.choices = [Mock(message=Mock(content=content))]
    return completion


class FaithfulnessServiceTests(unittest.TestCase):
    def setUp(self):
        self.provider_patch = patch.object(
            settings, "HF_JUDGE_PROVIDER", "test-provider"
        )
        self.provider_patch.start()

    def tearDown(self):
        faithfulness_service.get_judge_client.cache_clear()
        self.provider_patch.stop()

    def test_parses_a_valid_judgment(self):
        judgment = faithfulness_service.parse_judgment(
            '{"score": 0.75, "verdict": "partially_supported", '
            '"reason": "One claim is unsupported."}',
            "faithfulness_judge.v1"
        )

        self.assertEqual(0.75, judgment.score)
        self.assertEqual("partially_supported", judgment.verdict)
        self.assertEqual("faithfulness_judge.v1", judgment.prompt_version)

    def test_parser_rejects_extra_fields_and_old_verdicts(self):
        invalid_responses = [
            '{"score": 1, "verdict": "supported", "reason": "OK", "extra": true}',
            '{"score": 1, "verdict": "pass", "reason": "Old contract"}',
            '{"score": 1.1, "verdict": "supported", "reason": "Too high"}',
            '{"score": 1, "verdict": "supported", "reason": "   "}'
        ]

        for response in invalid_responses:
            with self.subTest(response=response), self.assertRaises(
                faithfulness_service.JudgeResponseError
            ):
                faithfulness_service.parse_judgment(
                    response, "faithfulness_judge.v2"
                )

    def test_valid_structured_json_is_requested_and_parsed(self):
        client = Mock()
        client.chat.completions.create.return_value = completion_with(
            '{"score": 1, "verdict": "supported", "reason": "Supported."}'
        )

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service, "get_judge_client", return_value=client
        ):
            judgment = faithfulness_service.judge_faithfulness(
                "Question", "Answer", "Context"
            )

        self.assertEqual("supported", judgment.verdict)
        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(0, call["temperature"])
        self.assertEqual(
            faithfulness_service.JUDGE_RESPONSE_FORMAT,
            call["response_format"]
        )
        schema = call["response_format"]["json_schema"]["schema"]
        self.assertEqual({"type": "number"}, schema["properties"]["score"])
        self.assertEqual({"type": "string"}, schema["properties"]["reason"])
        self.assertNotIn("additionalProperties", schema)

    def test_metadata_requires_explicit_structured_output_support(self):
        response = Mock()
        response.json.return_value = {"data": {"providers": [{
            "provider": "test-provider",
            "status": "live",
            "supports_structured_output": True
        }]}}

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service.httpx, "get", return_value=response
        ) as metadata_request:
            result = faithfulness_service.verify_structured_output_metadata()

        self.assertTrue(result["supports_structured_output"])
        metadata_request.assert_called_once()

    def test_metadata_fails_closed_when_support_is_not_true(self):
        response = Mock()
        response.json.return_value = {"data": {"providers": [{
            "provider": "test-provider",
            "status": "live",
            "supports_structured_output": False
        }]}}

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service.httpx, "get", return_value=response
        ), self.assertRaisesRegex(
            faithfulness_service.JudgeProviderCapabilityError,
            "supports_structured_output=False"
        ):
            faithfulness_service.verify_structured_output_metadata()

    def test_preflight_malformed_response_is_not_retried(self):
        client = Mock()
        client.chat.completions.create.return_value = completion_with("not json")

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service,
            "verify_structured_output_metadata",
            return_value={"status": "live"}
        ), patch.object(
            faithfulness_service, "get_judge_client", return_value=client
        ), self.assertLogs(
            faithfulness_service.logger, "ERROR"
        ), self.assertRaisesRegex(
            faithfulness_service.JudgeProviderCapabilityError,
            "schema preflight failed"
        ):
            faithfulness_service.run_judge_preflight()

        client.chat.completions.create.assert_called_once()

    def test_preflight_accepts_one_schema_conformant_response(self):
        client = Mock()
        client.chat.completions.create.return_value = completion_with(
            '{"score": 1, "verdict": "supported", "reason": "Supported."}'
        )

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service,
            "verify_structured_output_metadata",
            return_value={"status": "live"}
        ), patch.object(
            faithfulness_service, "get_judge_client", return_value=client
        ):
            result = faithfulness_service.run_judge_preflight()

        self.assertEqual("test-provider", result["provider"])
        self.assertTrue(result["supports_structured_output"])
        client.chat.completions.create.assert_called_once()

    def test_invalid_json_is_retried_exactly_once(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            completion_with("not json"),
            completion_with(
                '{"score": 1, "verdict": "supported", "reason": "Supported."}'
            )
        ]

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service,
            "get_judge_client",
            return_value=client
        ):
            with self.assertLogs(faithfulness_service.logger, "WARNING") as logs:
                judgment = faithfulness_service.judge_faithfulness(
                    "Question", "Answer [S1].", "[S1] Context"
                )

        self.assertEqual(1.0, judgment.score)
        self.assertEqual(2, client.chat.completions.create.call_count)
        self.assertIn("raw_content='not json'", "\n".join(logs.output))

    def test_two_malformed_responses_stop_after_one_retry(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            completion_with("first invalid"), completion_with("second invalid")
        ]

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service, "get_judge_client", return_value=client
        ), self.assertLogs(faithfulness_service.logger, "WARNING") as logs:
            with self.assertRaises(faithfulness_service.JudgeResponseError):
                faithfulness_service.judge_faithfulness(
                    "Question", "Answer", "Context"
                )

        self.assertEqual(2, client.chat.completions.create.call_count)
        self.assertIn("raw_content='second invalid'", "\n".join(logs.output))

    def test_low_valid_score_does_not_trigger_a_retry(self):
        client = Mock()
        client.chat.completions.create.return_value = completion_with(
            '{"score": 0, "verdict": "unsupported", "reason": "Unsupported."}'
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

    def test_pre_inference_http_failure_is_not_retried(self):
        client = Mock()
        response = httpx.Response(
            429,
            request=httpx.Request("POST", "https://router.huggingface.co/v1/chat")
        )
        client.chat.completions.create.side_effect = HfHubHTTPError(
            "rate limited", response=response
        )

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service,
            "get_judge_client",
            return_value=client
        ), self.assertRaisesRegex(HfHubHTTPError, "rate limited"):
            faithfulness_service.judge_faithfulness(
                "Question", "Answer", "Context"
            )

        client.chat.completions.create.assert_called_once()

    def test_grammar_compilation_422_has_a_capability_error_without_retry(self):
        client = Mock()
        response = httpx.Response(
            422,
            request=httpx.Request("POST", "https://router.huggingface.co/v1/chat")
        )
        client.chat.completions.create.side_effect = HfHubHTTPError(
            "Input validation error: grammar is not valid: "
            "failed to compile grammar",
            response=response,
            server_message="grammar is not valid: failed to compile grammar"
        )

        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            faithfulness_service, "get_judge_client", return_value=client
        ), self.assertRaises(
            faithfulness_service.JudgeProviderCapabilityError
        ) as raised:
            faithfulness_service.judge_faithfulness("Question", "Answer", "Context")

        message = str(raised.exception)
        self.assertIn("provider=test-provider", message)
        self.assertIn("model=test-judge", message)
        self.assertIn("status=422", message)
        self.assertIn("detail=grammar is not valid", message)
        client.chat.completions.create.assert_called_once()

    def test_cached_client_is_constructed_with_pinned_provider(self):
        with patch.object(settings, "HF_JUDGE_MODEL", "test-judge"), patch.object(
            settings, "HF_JUDGE_PROVIDER", "nscale"
        ), patch.object(settings, "HF_TOKEN", "test-token"), patch.object(
            faithfulness_service, "InferenceClient"
        ) as client_class:
            faithfulness_service.get_judge_client()

        client_class.assert_called_once_with(
            provider="nscale", api_key="test-token"
        )

    def test_runner_requires_an_explicit_judge_model(self):
        with patch.object(settings, "HF_JUDGE_MODEL", None), self.assertRaisesRegex(
            faithfulness_service.JudgeConfigurationError,
            "HF_JUDGE_MODEL"
        ):
            faithfulness_service.require_judge_model()

    def test_runner_requires_an_explicit_judge_provider(self):
        with patch.object(
            settings, "HF_JUDGE_PROVIDER", None
        ), self.assertRaisesRegex(
            faithfulness_service.JudgeConfigurationError,
            "HF_JUDGE_PROVIDER"
        ):
            faithfulness_service.require_judge_provider()


if __name__ == "__main__":
    unittest.main()

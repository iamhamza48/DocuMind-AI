import os
import unittest
from unittest.mock import Mock, patch


# Import-time client setup needs a token, but this unit test never calls the API.
os.environ.setdefault("HF_TOKEN", "test-token")

from app.core.config import settings

# Other test modules may have created Settings before this module is imported.
settings.HF_TOKEN = settings.HF_TOKEN or "test-token"

from app.services import llm_service


class LlmServiceTests(unittest.TestCase):
    def test_generation_returns_and_logs_the_active_prompt_version(self):
        completion = Mock()
        completion.choices = [Mock(message=Mock(content="Supported answer [S1]."))]
        chunks = [{
            "source_tag": "S1",
            "document_id": "doc-1",
            "file_name": "guide.pdf",
            "page_number": 2,
            "chunk_text": "Supported answer"
        }]

        with patch.object(llm_service, "client") as client, self.assertLogs(
            llm_service.logger,
            level="INFO"
        ) as logs:
            client.chat.completions.create.return_value = completion
            result = llm_service.generate_answer("What is supported?", chunks)

        self.assertEqual("Supported answer [S1].", result.answer)
        self.assertEqual("answer.v1", result.prompt_version)
        self.assertIn("prompt_version=answer.v1", logs.output[0])
        sent_prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertIn("What is supported?", sent_prompt)
        self.assertIn("Source [S1]", sent_prompt)


if __name__ == "__main__":
    unittest.main()

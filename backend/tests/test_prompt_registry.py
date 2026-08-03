import tempfile
import unittest
from pathlib import Path
from textwrap import dedent

from app.services.prompt_registry import (
    PromptConfigError,
    get_prompt,
    load_prompt_registry
)


VALID_CONFIG = """
answer:
  active_version: v2
  required_variables: [question]
  versions:
    v1:
      template: "Old answer for {question}"
    v2:
      template: "New answer for {question}"
"""


class PromptRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_directory.name) / "prompts.yaml"
        self.write_config(VALID_CONFIG)
        load_prompt_registry.cache_clear()

    def tearDown(self):
        load_prompt_registry.cache_clear()
        self.temp_directory.cleanup()

    def write_config(self, content: str):
        self.path.write_text(dedent(content), encoding="utf-8")

    def test_selects_active_version_and_keeps_older_version_available(self):
        active = get_prompt("answer", path=self.path)
        older = get_prompt("answer", version="v1", path=self.path)

        self.assertEqual("answer.v2", active.qualified_version)
        self.assertEqual("New answer for a test", active.render(question="a test"))
        self.assertEqual("answer.v1", older.qualified_version)

    def test_successful_load_is_cached_until_restart(self):
        first = load_prompt_registry(self.path)
        self.write_config("not: [valid: yaml")

        second = load_prompt_registry(self.path)

        self.assertIs(first, second)

    def test_rejects_an_active_version_that_does_not_exist(self):
        self.write_config(VALID_CONFIG.replace("active_version: v2", "active_version: v3"))

        with self.assertRaisesRegex(PromptConfigError, "answer.v3.*does not exist"):
            load_prompt_registry(self.path)

    def test_rejects_a_version_missing_a_required_variable(self):
        self.write_config(VALID_CONFIG.replace("New answer for {question}", "New answer"))

        with self.assertRaisesRegex(PromptConfigError, "answer.v2.*question"):
            load_prompt_registry(self.path)

    def test_rejects_an_undeclared_template_variable(self):
        self.write_config(VALID_CONFIG.replace(
            "New answer for {question}",
            "New answer for {question} from {context}"
        ))

        with self.assertRaisesRegex(PromptConfigError, "undeclared: context"):
            load_prompt_registry(self.path)


if __name__ == "__main__":
    unittest.main()

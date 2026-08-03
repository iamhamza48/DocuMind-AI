from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Formatter

import yaml


DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "prompts.yaml"
)


class PromptConfigError(RuntimeError):
    """A clear deployment error for an unusable prompt configuration."""


@dataclass(frozen=True)
class PromptTemplate:
    family: str
    version: str
    template: str
    required_variables: tuple[str, ...]

    @property
    def qualified_version(self) -> str:
        return f"{self.family}.{self.version}"

    def render(self, **variables: str) -> str:
        missing = set(self.required_variables) - variables.keys()
        if missing:
            names = ", ".join(sorted(missing))
            raise PromptConfigError(
                f"Prompt {self.qualified_version} needs variables: {names}"
            )
        return self.template.format(**variables)


@dataclass(frozen=True)
class PromptFamily:
    active_version: str
    versions: dict[str, PromptTemplate]


def _template_variables(template: str) -> set[str]:
    # Parsing placeholders before serving requests catches broken versions early.
    return {
        field_name
        for _, field_name, _, _ in Formatter().parse(template)
        if field_name
    }


@lru_cache(maxsize=None)
def load_prompt_registry(
    path: Path = DEFAULT_PROMPT_PATH
) -> dict[str, PromptFamily]:
    try:
        with Path(path).open("r", encoding="utf-8") as prompt_file:
            data = yaml.safe_load(prompt_file)
    except FileNotFoundError as error:
        raise PromptConfigError(f"Prompt file not found: {path}") from error
    except yaml.YAMLError as error:
        raise PromptConfigError(f"Prompt YAML is invalid: {error}") from error
    except OSError as error:
        raise PromptConfigError(f"Prompt file cannot be read: {path}") from error

    if not isinstance(data, dict) or not data:
        raise PromptConfigError("Prompt file must contain at least one family")

    registry = {}
    for family, config in data.items():
        if not isinstance(family, str) or not isinstance(config, dict):
            raise PromptConfigError(f"Prompt family '{family}' must be a mapping")

        active = config.get("active_version")
        versions = config.get("versions")
        required = config.get("required_variables")
        if not isinstance(active, str) or not active:
            raise PromptConfigError(f"Prompt family '{family}' needs active_version")
        if not isinstance(versions, dict) or not versions:
            raise PromptConfigError(f"Prompt family '{family}' needs versions")
        if not isinstance(required, list) or not all(
            isinstance(name, str) and name for name in required
        ):
            raise PromptConfigError(
                f"Prompt family '{family}' needs required_variables"
            )
        if active not in versions:
            raise PromptConfigError(
                f"Active prompt version '{family}.{active}' does not exist"
            )

        parsed_versions = {}
        for version, definition in versions.items():
            if not isinstance(version, str) or not version:
                raise PromptConfigError(f"Prompt family '{family}' has an invalid version")
            template = definition.get("template") if isinstance(definition, dict) else None
            if not isinstance(template, str) or not template.strip():
                raise PromptConfigError(f"Prompt '{family}.{version}' needs a template")
            try:
                variables = _template_variables(template)
            except ValueError as error:
                raise PromptConfigError(
                    f"Prompt '{family}.{version}' has invalid placeholders"
                ) from error
            missing = set(required) - variables
            if missing:
                names = ", ".join(sorted(missing))
                raise PromptConfigError(f"Prompt '{family}.{version}' misses: {names}")
            unexpected = variables - set(required)
            if unexpected:
                names = ", ".join(sorted(unexpected))
                raise PromptConfigError(f"Prompt '{family}.{version}' has undeclared: {names}")
            parsed_versions[version] = PromptTemplate(
                family, version, template, tuple(required)
            )
        registry[family] = PromptFamily(active, parsed_versions)

    return registry


def get_prompt(
    family: str,
    version: str | None = None,
    path: Path = DEFAULT_PROMPT_PATH
) -> PromptTemplate:
    registry = load_prompt_registry(path)
    if family not in registry:
        raise PromptConfigError(f"Unknown prompt family: {family}")

    prompt_family = registry[family]
    selected = version or prompt_family.active_version
    if selected not in prompt_family.versions:
        raise PromptConfigError(f"Unknown prompt version: {family}.{selected}")
    return prompt_family.versions[selected]


def validate_prompt_registry() -> None:
    """Load once during API startup so configuration failures are immediate."""
    load_prompt_registry(DEFAULT_PROMPT_PATH)

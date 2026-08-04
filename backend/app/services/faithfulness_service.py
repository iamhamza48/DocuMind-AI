import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import quote

import httpx
from huggingface_hub import InferenceClient
from huggingface_hub.utils import HfHubHTTPError

from app.core.config import settings
from app.services.prompt_registry import get_prompt


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

VERDICTS = {"supported", "partially_supported", "unsupported"}
JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "faithfulness_judgment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "score": {"type": "number"},
                "verdict": {"type": "string", "enum": sorted(VERDICTS)},
                "reason": {"type": "string"}
            },
            "required": ["score", "verdict", "reason"]
        }
    }
}


class JudgeConfigurationError(RuntimeError):
    """The offline judge cannot run with the current environment."""


class JudgeResponseError(ValueError):
    """The provider responded, but its content violated the JSON contract."""


class JudgeProviderCapabilityError(RuntimeError):
    """The selected provider cannot enforce the required structured output."""


@dataclass(frozen=True)
class FaithfulnessJudgment:
    score: float
    verdict: str
    reason: str
    prompt_version: str

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "verdict": self.verdict,
            "reason": self.reason,
            "prompt_version": self.prompt_version
        }


def parse_judgment(
    response_text: str,
    prompt_version: str
) -> FaithfulnessJudgment:
    try:
        data = json.loads(response_text.strip())
    except (json.JSONDecodeError, AttributeError) as error:
        raise JudgeResponseError("Judge response is not valid JSON") from error

    if not isinstance(data, dict):
        raise JudgeResponseError("Judge JSON must be an object")
    if set(data) != {"score", "verdict", "reason"}:
        raise JudgeResponseError(
            "Judge JSON must contain exactly score, verdict, and reason"
        )

    score = data.get("score")
    verdict = data.get("verdict")
    reason = data.get("reason")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise JudgeResponseError("Judge score must be a number")
    if not 0 <= float(score) <= 1:
        raise JudgeResponseError("Judge score must be between 0 and 1")
    if not isinstance(verdict, str) or verdict.lower() not in VERDICTS:
        raise JudgeResponseError(
            "Judge verdict must be supported, partially_supported, or unsupported"
        )
    if not isinstance(reason, str) or not reason.strip():
        raise JudgeResponseError("Judge reason must be a non-empty string")

    return FaithfulnessJudgment(
        score=round(float(score), 4),
        verdict=verdict.lower(),
        reason=reason.strip(),
        prompt_version=prompt_version
    )


def require_judge_model() -> str:
    if not settings.HF_JUDGE_MODEL:
        raise JudgeConfigurationError(
            "HF_JUDGE_MODEL is required to run offline evaluation"
        )
    if not settings.HF_TOKEN:
        raise JudgeConfigurationError(
            "HF_TOKEN is required to call the Hugging Face judge"
        )
    return settings.HF_JUDGE_MODEL


def require_judge_provider() -> str:
    if not settings.HF_JUDGE_PROVIDER:
        raise JudgeConfigurationError(
            "HF_JUDGE_PROVIDER is required to run offline evaluation"
        )
    return settings.HF_JUDGE_PROVIDER


@lru_cache(maxsize=1)
def get_judge_client() -> InferenceClient:
    require_judge_model()
    provider = require_judge_provider()
    return InferenceClient(provider=provider, api_key=settings.HF_TOKEN)


def _is_structured_output_capability_error(error: HfHubHTTPError) -> bool:
    status_code = getattr(getattr(error, "response", None), "status_code", None)
    detail = str(error).lower()
    capability_terms = (
        "response_format",
        "json schema",
        "json_schema",
        "structured",
        "grammar is not valid",
        "failed to compile grammar"
    )
    return status_code in {400, 422} and any(
        term in detail for term in capability_terms
    )


def _safe_provider_detail(error: HfHubHTTPError) -> str:
    detail = getattr(error, "server_message", None) or str(error)
    # One line is readable in CI and prevents control characters altering logs.
    return " ".join(str(detail).split())[:500]


def verify_structured_output_metadata() -> dict:
    model = require_judge_model()
    provider = require_judge_provider()
    url = f"https://router.huggingface.co/v1/models/{quote(model, safe='/')}"
    try:
        response = httpx.get(url, timeout=15)
        response.raise_for_status()
        providers = response.json()["data"]["providers"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
        raise JudgeProviderCapabilityError(
            f"Judge capability lookup failed: provider={provider}, "
            f"model={model}, detail={str(error)[:500]}"
        ) from error

    provider_data = next(
        (item for item in providers if item.get("provider") == provider),
        None
    )
    supported = (
        provider_data.get("supports_structured_output")
        if provider_data else None
    )
    if supported is not True:
        raise JudgeProviderCapabilityError(
            "Judge provider lacks verified structured output: "
            f"provider={provider}, model={model}, "
            f"supports_structured_output={supported!r}"
        )
    return provider_data


def _request_judge_content(model: str, provider: str, prompt: str) -> str:
    try:
        completion = get_judge_client().chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0,
            response_format=JUDGE_RESPONSE_FORMAT
        )
    except HfHubHTTPError as error:
        if _is_structured_output_capability_error(error):
            status = getattr(
                getattr(error, "response", None), "status_code", "unknown"
            )
            raise JudgeProviderCapabilityError(
                "Judge structured-output capability error: "
                f"provider={provider}, model={model}, status={status}, "
                f"detail={_safe_provider_detail(error)}"
            ) from error
        raise
    return completion.choices[0].message.content


def run_judge_preflight() -> dict:
    model = require_judge_model()
    provider = require_judge_provider()
    provider_data = verify_structured_output_metadata()
    prompt_template = get_prompt("faithfulness_judge")
    prompt = prompt_template.render(
        question="What is the calibration code?",
        answer="The calibration code is PREFLIGHT-001.",
        context="[S1] The calibration code is PREFLIGHT-001."
    )
    raw_content = _request_judge_content(model, provider, prompt)
    try:
        parse_judgment(raw_content, prompt_template.qualified_version)
    except JudgeResponseError as error:
        logger.error("Judge preflight raw_content=%r error=%s", raw_content, error)
        raise JudgeProviderCapabilityError(
            f"Judge schema preflight failed: provider={provider}, model={model}, "
            f"detail={error}"
        ) from error
    return {
        "provider": provider,
        "model": model,
        "supports_structured_output": True,
        "prompt_version": prompt_template.qualified_version,
        "provider_status": provider_data.get("status")
    }


def judge_faithfulness(
    question: str,
    answer: str,
    context: str
) -> FaithfulnessJudgment:
    model = require_judge_model()
    provider = require_judge_provider()
    prompt_template = get_prompt("faithfulness_judge")
    prompt = prompt_template.render(
        question=question,
        answer=answer,
        context=context
    )

    for attempt in range(2):
        logger.info(
            "Judging faithfulness with prompt_version=%s",
            prompt_template.qualified_version
        )
        raw_content = _request_judge_content(model, provider, prompt)
        try:
            return parse_judgment(
                raw_content,
                prompt_template.qualified_version
            )
        except JudgeResponseError as error:
            # %r escapes control characters while preserving the returned format.
            logger.warning(
                "Invalid judge response attempt=%s/2 raw_content=%r error=%s",
                attempt + 1,
                raw_content,
                error
            )
            if attempt == 1:
                raise
            logger.warning("Judge JSON was invalid; retrying exactly once")

    raise AssertionError("Judge retry loop ended unexpectedly")

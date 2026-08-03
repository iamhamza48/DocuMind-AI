import json
import logging
from dataclasses import dataclass
from functools import lru_cache

from huggingface_hub import InferenceClient

from app.core.config import settings
from app.services.prompt_registry import get_prompt


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class JudgeConfigurationError(RuntimeError):
    """The offline judge cannot run with the current environment."""


class JudgeResponseError(ValueError):
    """The provider responded, but its content violated the JSON contract."""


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

    score = data.get("score")
    verdict = data.get("verdict")
    reason = data.get("reason")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise JudgeResponseError("Judge score must be a number")
    if not 0 <= float(score) <= 1:
        raise JudgeResponseError("Judge score must be between 0 and 1")
    if not isinstance(verdict, str) or verdict.lower() not in {"pass", "fail"}:
        raise JudgeResponseError("Judge verdict must be pass or fail")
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


@lru_cache(maxsize=1)
def get_judge_client() -> InferenceClient:
    require_judge_model()
    return InferenceClient(api_key=settings.HF_TOKEN)


def judge_faithfulness(
    question: str,
    answer: str,
    context: str
) -> FaithfulnessJudgment:
    model = require_judge_model()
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
        completion = get_judge_client().chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0
        )
        try:
            return parse_judgment(
                completion.choices[0].message.content,
                prompt_template.qualified_version
            )
        except JudgeResponseError:
            if attempt == 1:
                raise
            logger.warning("Judge JSON was invalid; retrying exactly once")

    raise AssertionError("Judge retry loop ended unexpectedly")

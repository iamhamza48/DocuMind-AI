import re
from dataclasses import asdict, dataclass


NOT_FOUND_RESPONSE = "I could not find this information in the uploaded document."
CITATION_FAILURE_RESPONSE = (
    "I could not produce a fully cited answer from the uploaded document."
)

_CITATION_PATTERN = re.compile(r"\[S(\d+)\]")
_SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_PATTERN = re.compile(r"\b\w+\b")


@dataclass(frozen=True)
class CitationValidation:
    valid: bool
    cited_tags: list[str]
    invalid_tags: list[str]
    uncited_claims: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def label_source_chunks(chunks: list[dict]) -> list[dict]:
    """Copy chunks before labeling so retrieval diagnostics stay unchanged."""
    return [
        {**chunk, "source_tag": f"S{index}"}
        for index, chunk in enumerate(chunks, start=1)
    ]


def validate_citations(
    answer: str,
    source_chunks: list[dict]
) -> CitationValidation:
    allowed_tags = {chunk["source_tag"] for chunk in source_chunks}
    cited_tags = list(dict.fromkeys(
        f"S{number}" for number in _CITATION_PATTERN.findall(answer)
    ))
    invalid_tags = [tag for tag in cited_tags if tag not in allowed_tags]

    # The exact abstention is safe without a citation because it makes no claim.
    if answer.strip() == NOT_FOUND_RESPONSE:
        return CitationValidation(True, cited_tags, invalid_tags, [])

    uncited_claims = []
    for sentence in _SENTENCE_PATTERN.split(answer.strip()):
        plain_sentence = _CITATION_PATTERN.sub("", sentence).strip(" -*\t")
        # Short headings/fragments are ignored; substantive sentences need evidence.
        if len(_WORD_PATTERN.findall(plain_sentence)) >= 3:
            sentence_tags = {
                f"S{number}" for number in _CITATION_PATTERN.findall(sentence)
            }
            if not sentence_tags.intersection(allowed_tags):
                uncited_claims.append(plain_sentence)

    valid = bool(cited_tags) and not invalid_tags and not uncited_claims
    return CitationValidation(valid, cited_tags, invalid_tags, uncited_claims)


def enforce_citations(answer: str, validation: CitationValidation) -> str:
    """Never expose an answer after deterministic citation checks reject it."""
    return answer if validation.valid else CITATION_FAILURE_RESPONSE

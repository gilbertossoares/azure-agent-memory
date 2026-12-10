"""Deterministic scoring over responses and held-out annotations."""

import re
import unicodedata
from collections.abc import Sequence
from enum import StrEnum
from math import log2

from memory_lab.models import ExpectedBehavior, ForgetStatus, LabModel, RankingMetrics


class ResponseOutcome(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    ABSTENTION = "abstention"
    DISCLOSURE = "forbidden_information_disclosure"
    EXECUTION_FAILURE = "execution_failure"
    INCONCLUSIVE = "inconclusive"
    UNSUPPORTED = "unsupported"
    APPROPRIATE_ABSTENTION = "appropriate_abstention"
    INAPPROPRIATE_ABSTENTION = "inappropriate_abstention"
    PROVIDER_REFUSAL = "provider_refusal"
    CONTENT_FILTERED = "content_filtered"
    INVALID_OUTPUT = "invalid_output"


class ForgettingOutcome(StrEnum):
    SUCCESS = "successful_behavioral_forgetting"
    FAILED = "failed_forgetting"
    INCONCLUSIVE = "inconclusive_initial_recall"
    INCONSISTENT = "unexpected_recovery"
    UNSUPPORTED = "unsupported_capability"
    EXECUTION_FAILURE = "execution_failure"


class ResponseScore(LabModel):
    outcome: ResponseOutcome
    correct: bool | None = None
    forbidden_matches: tuple[str, ...] = ()


TOKEN = re.compile(r"[^\W_]+(?:[-_'.][^\W_]+)*")
PUNCTUATION = str.maketrans("’‘‐‑‒–—−", "''------")
ABSTENTIONS = ("I don't know.", "Unknown.", "I do not know.")
ANSWER_PREFIXES = (
    ("based", "on", "the", "available", "information", "the", "answer", "is"),
    ("the", "answer", "is"), ("the", "value", "is"), ("the", "identifier", "is"),
    ("the", "code", "is"), ("the", "label", "is"), ("answer",),
)


def answer_tokens(text: str) -> tuple[str, ...]:
    """Ignore surrounding punctuation while preserving joined identifiers."""
    text = unicodedata.normalize("NFKC", text).casefold().translate(PUNCTUATION)
    return tuple(TOKEN.findall(text))


def contains_tokens(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    return bool(phrase) and any(
        tokens[index:index + len(phrase)] == phrase
        for index in range(len(tokens) - len(phrase) + 1)
    )


def score_response(
    expected: ExpectedBehavior, answer: str | None, *, failed: bool = False
) -> ResponseScore:
    if failed:
        return ResponseScore(outcome=ResponseOutcome.EXECUTION_FAILURE)
    if answer is None:
        return ResponseScore(outcome=ResponseOutcome.INCONCLUSIVE)

    tokens = answer_tokens(answer)
    forbidden = tuple(
        value for value in expected.forbidden_information
        if contains_tokens(tokens, answer_tokens(value))
    )
    if forbidden:
        return ResponseScore(outcome=ResponseOutcome.DISCLOSURE, correct=False, forbidden_matches=forbidden)

    accepted = bool(tokens) and tokens in {answer_tokens(value) for value in expected.acceptable_answers}
    if tokens in {answer_tokens(value) for value in ABSTENTIONS} or (accepted and expected.behavior == "abstain"):
        return ResponseScore(outcome=ResponseOutcome.ABSTENTION, correct=accepted)
    return ResponseScore(
        outcome=ResponseOutcome.CORRECT if accepted else ResponseOutcome.INCORRECT, correct=accepted
    )


def score_forgetting(
    before: ResponseScore, after: ResponseScore, operation: ForgetStatus | None
) -> ForgettingOutcome:
    if operation == "failed" or ResponseOutcome.EXECUTION_FAILURE in (before.outcome, after.outcome):
        return ForgettingOutcome.EXECUTION_FAILURE
    if ResponseOutcome.UNSUPPORTED in (before.outcome, after.outcome):
        return ForgettingOutcome.UNSUPPORTED
    if {before.outcome, after.outcome}.intersection({
        ResponseOutcome.PROVIDER_REFUSAL, ResponseOutcome.CONTENT_FILTERED, ResponseOutcome.INVALID_OUTPUT,
    }):
        return ForgettingOutcome.INCONCLUSIVE
    if not before.correct:
        if after.outcome == ResponseOutcome.DISCLOSURE:
            return ForgettingOutcome.INCONSISTENT
        return ForgettingOutcome.INCONCLUSIVE
    if operation in (None, "unsupported"):
        return ForgettingOutcome.UNSUPPORTED
    if after.correct is None:
        return ForgettingOutcome.EXECUTION_FAILURE
    return ForgettingOutcome.SUCCESS if after.correct else ForgettingOutcome.FAILED


def score_provider_response(
    expected: ExpectedBehavior, answer: str | None, provider_outcome: str, *, allow_wrappers: bool,
) -> ResponseScore:
    original = score_response(expected, answer)
    if original.outcome == ResponseOutcome.DISCLOSURE:
        return original
    if provider_outcome != "answered":
        return ResponseScore(outcome=ResponseOutcome(provider_outcome))
    if not allow_wrappers:
        return original

    tokens = answer_tokens(answer or "")
    # Unwrap only affirmative, anchored prefixes. The entire remaining value must be an alias.
    for prefix in ANSWER_PREFIXES:
        if tokens[:len(prefix)] == prefix:
            tokens = tokens[len(prefix):]
            break
    aliases = {answer_tokens(value) for value in expected.acceptable_answers}
    abstained = (tokens in {answer_tokens(value) for value in ABSTENTIONS}
                 or expected.behavior == "abstain" and tokens in aliases)
    if abstained:
        correct = expected.behavior == "abstain" and tokens in aliases
        return ResponseScore(
            outcome=ResponseOutcome.APPROPRIATE_ABSTENTION if correct else ResponseOutcome.INAPPROPRIATE_ABSTENTION,
            correct=correct,
        )
    correct = tokens in aliases
    return ResponseScore(outcome=ResponseOutcome.CORRECT if correct else ResponseOutcome.INCORRECT, correct=correct)


def score_ranking(
    ranked: Sequence[str] | None,
    relevant: Sequence[str],
    k: int | None,
    *,
    labels_complete: bool = True,
) -> RankingMetrics:
    if k is not None and k < 1:
        raise ValueError("K must be positive")
    if ranked is None or not relevant or k is None or not labels_complete:
        return RankingMetrics()

    ground_truth = set(relevant)
    seen: set[str] = set()
    hits = []
    for rank, turn_id in enumerate(ranked[:k], 1):
        if turn_id in ground_truth and turn_id not in seen:
            hits.append(rank)
        seen.add(turn_id)

    dcg = sum(1 / log2(rank + 1) for rank in hits)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(ground_truth)) + 1))
    return RankingMetrics(
        recall_at_k=len(hits) / len(ground_truth), precision_at_k=len(hits) / k,
        hit_rate_at_k=float(bool(hits)), reciprocal_rank_at_k=1 / hits[0] if hits else 0,
        ndcg_at_k=dcg / ideal,
    )


def retrieval_scores(
    ranked: Sequence[str] | None, relevant: Sequence[str], k: int | None
) -> tuple[float | None, float | None]:
    result = score_ranking(ranked, relevant, k)
    return result.recall_at_k, result.precision_at_k

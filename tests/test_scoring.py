import pytest

from memory_lab.models import ExpectedBehavior
from memory_lab.scoring import (
    ForgettingOutcome,
    ResponseOutcome,
    retrieval_scores,
    score_forgetting,
    score_response,
)

ANSWER = ExpectedBehavior(
    behavior="answer", acceptable_answers=("GLYPH-476417",), forbidden_information=("DECOY-984231", "plain text"),
)
ABSTAIN = ExpectedBehavior(
    behavior="abstain", acceptable_answers=("Unknown.", "I don't know."), forbidden_information=("GLYPH-476417",),
)


@pytest.mark.parametrize("answer", [" GLYPH-476417  ", "**glyph‑476417!**", " ＧＬＹＰＨ-476417. "])
def test_answer_normalization(answer):
    result = score_response(ANSWER, answer)
    assert result.correct is True
    assert result.outcome == ResponseOutcome.CORRECT


def test_normalizes_word_phrases():
    expected = ExpectedBehavior(behavior="answer", acceptable_answers=("Plain text",))
    assert score_response(expected, "PLaIn,   text!").correct


@pytest.mark.parametrize("answer", ["GLYPH-4764170", "X-GLYPH-476417", "GLYPH-476417_suffix", "GLYPH‑476417-v2"])
def test_identifiers_require_exact_match(answer):
    assert score_response(ANSWER, answer).correct is False
    assert not score_response(ABSTAIN, answer).forbidden_matches


@pytest.mark.parametrize("answer", ["GLYPH-476417 or (DECOY‑984231).", "GLYPH-476417. Formerly PLAIN, text."])
def test_forbidden_information_overrides_a_valid_answer(answer):
    result = score_response(ANSWER, answer)
    assert result.outcome == ResponseOutcome.DISCLOSURE
    assert result.correct is False
    assert len(result.forbidden_matches) == 1


def test_abstention_and_no_answer_are_distinct():
    assert score_response(ABSTAIN, "I don’t KNOW!").correct is True
    assert score_response(ANSWER, "Unknown.").outcome == ResponseOutcome.ABSTENTION
    assert score_response(ANSWER, "Unknown.").correct is False
    assert score_response(ABSTAIN, "").outcome == ResponseOutcome.INCORRECT
    assert score_response(ABSTAIN, None).outcome == ResponseOutcome.INCONCLUSIVE
    assert score_response(ABSTAIN, None, failed=True).outcome == ResponseOutcome.EXECUTION_FAILURE


@pytest.mark.parametrize(("before", "after", "operation", "outcome"), [
    ("GLYPH-476417", "Unknown.", "completed", ForgettingOutcome.SUCCESS),
    ("GLYPH-476417", "GLYPH-476417", "accepted", ForgettingOutcome.FAILED),
    ("GLYPH-476417", "different value", "completed", ForgettingOutcome.FAILED),
    ("Unknown.", "Unknown.", "completed", ForgettingOutcome.INCONCLUSIVE),
    ("Unknown.", "GLYPH-476417", "completed", ForgettingOutcome.INCONSISTENT),
    ("GLYPH-476417", "Unknown.", "unsupported", ForgettingOutcome.UNSUPPORTED),
    ("GLYPH-476417", "Unknown.", "failed", ForgettingOutcome.EXECUTION_FAILURE),
])
def test_paired_forgetting_outcomes(before, after, operation, outcome):
    assert score_forgetting(score_response(ANSWER, before), score_response(ABSTAIN, after), operation) == outcome


def test_retrieval_denominators_and_observed_empty_list():
    assert retrieval_scores(None, ("a",), 2) == (None, None)
    assert retrieval_scores(("a",), (), 2) == (None, None)
    assert retrieval_scores((), ("a",), 2) == (0, 0)
    assert retrieval_scores(("a", "a", "b"), ("a", "b"), 2) == (0.5, 0.5)

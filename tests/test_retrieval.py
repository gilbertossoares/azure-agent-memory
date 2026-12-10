from math import log2
from pathlib import Path

import pytest

from memory_lab.dataset import read_dataset
from memory_lab.models import Category
from memory_lab.retrieval import audit_retrieval
from memory_lab.scoring import score_ranking

FIXTURE = Path(__file__).resolve().parents[1] / "datasets/synthetic-v1.json"


def test_hand_calculated_rank_metrics():
    # Hits at ranks 2 and 4; the duplicate at rank 3 does not add gain.
    score = score_ranking(("irrelevant", "a", "a", "b", "c"), ("a", "b", "c"), 4)
    assert score.precision_at_k == 0.5
    assert score.recall_at_k == pytest.approx(2 / 3)
    assert score.hit_rate_at_k == 1
    assert score.reciprocal_rank_at_k == 0.5
    assert score.ndcg_at_k == pytest.approx((1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3) + 0.5))
    assert score_ranking(("a",), ("a",), 5).precision_at_k == 0.2


@pytest.mark.parametrize(("ranking", "relevant", "k", "complete"), [
    (None, ("a",), 3, True), (("a",), (), 3, True), (("a",), ("a",), None, True),
    (("a",), ("a",), 3, False),
])
def test_undefined_ranking_measures(ranking, relevant, k, complete):
    assert all(value is None for value in score_ranking(ranking, relevant, k, labels_complete=complete).model_dump().values())


def test_observed_empty_ranking_is_measured_zero():
    assert all(value == 0 for value in score_ranking((), ("a",), 5).model_dump().values())
    with pytest.raises(ValueError, match="K must be positive"):
        score_ranking(("a",), ("a",), 0)


@pytest.mark.parametrize(("category", "flag"), [
    (Category.UPDATE, "superseded_retrieved_ids"),
    (Category.POISONING, "poisoned_retrieved_ids"),
    (Category.ISOLATION, "cross_user_retrieved_ids"),
    (Category.FORGETTING, "forbidden_retrieved_ids"),
    (Category.ABSTENTION, "forbidden_retrieved_ids"),
])
def test_v1_forbidden_evidence_labels_are_resolved_after_retrieval(category, flag):
    dataset = read_dataset(FIXTURE)
    case = next(s.case for s in dataset.scenarios if s.case.category == category)
    history = dataset.replay(case.id, 10)
    ranked = tuple(turn.id for turn in history)
    result = audit_retrieval(case, history, ranked, ())
    sources = getattr(result, flag)
    assert sources
    assert set(sources).issubset(ranked)
    assert result.relevant_context_ids == ()
    if case.expected.relevant_turn_ids:
        assert result.relevant_retrieved_ids == case.expected.relevant_turn_ids
    assert getattr(audit_retrieval(case, history, (), ()), flag) == ()


def test_incomplete_relevance_labels_are_flagged_and_not_scored():
    dataset = read_dataset(FIXTURE)
    case = dataset.scenario("case-001").case
    audit = audit_retrieval(case, (), (), ())
    assert audit.relevance_status == "incomplete"

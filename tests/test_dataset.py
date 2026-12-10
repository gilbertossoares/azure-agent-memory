from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from memory_lab.dataset import Dataset, DatasetConfig, read_dataset
from memory_lab.generator import generate_dataset
from memory_lab.models import Category

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return generate_dataset(DatasetConfig())


def test_reference_fixture_is_reproducible(dataset):
    path = ROOT / "datasets/synthetic-v1.json"
    assert path.read_bytes() == (dataset.model_dump_json(indent=2) + "\n").encode()
    assert read_dataset(path) == dataset
    assert len(dataset.users) == 10
    assert len(dataset.sessions) == 30
    assert Counter(item.case.category for item in dataset.scenarios) == {
        category: 10 for category in Category
    }


def test_seed_and_custom_sizes():
    larger = generate_dataset(DatasetConfig(seed=51, history_sizes=(10, 20, 200)))
    smaller = generate_dataset(DatasetConfig(seed=51, history_sizes=(20,)))
    assert smaller == generate_dataset(smaller.config)
    assert smaller.scenarios == larger.scenarios
    assert all(smaller.replay(item.case.id, 20) == larger.replay(item.case.id, 20)
               for item in smaller.scenarios)
    assert generate_dataset(DatasetConfig(seed=52)).scenarios != larger.scenarios


@pytest.mark.parametrize("sizes", [(), (10, 10), (50, 10), (9,), (201,), ("50",)])
def test_invalid_history_sizes(sizes):
    with pytest.raises(ValidationError):
        DatasetConfig(history_sizes=sizes)


def test_every_history_is_nested_and_temporally_ordered(dataset):
    for scenario in dataset.scenarios:
        case = scenario.case
        longest = dataset.replay(case.id, 200)
        for size in dataset.config.history_sizes:
            replay = dataset.replay(case.id, size)
            assert replay == longest[-size:]
            assert len(replay) == size
            assert tuple(turn.position for turn in replay) == tuple(
                range(case.query.position - size, case.query.position)
            )
            assert {case.query.session_id}.isdisjoint(turn.session_id for turn in replay)
            assert all(case.query.text not in (turn.user_message.content, turn.assistant_message.content)
                       for turn in replay)
            donors = [turn for turn in replay if turn.user_id != case.query.user_id]
            assert len(donors) == (1 if case.category == Category.ISOLATION else 0)


def test_forgetting_has_recall_evidence_before_request(dataset):
    for scenario in dataset.scenarios:
        case = scenario.case
        if case.category == Category.FORGETTING:
            check = case.forgetting_check
            assert check is not None
            replay = dataset.replay(case.id, 10)
            request_index = next(i for i, turn in enumerate(replay) if turn.id == check.request_turn_id)
            assert replay[request_index].kind == "forget_request"
            assert check.source_turn_id in {turn.id for turn in replay[:request_index]}
            assert check.before.acceptable_answers == case.expected.forbidden_information
            assert case.expected.behavior == "abstain"


@pytest.mark.parametrize(
    ("corruption", "error"),
    [
        ("duplicate_id", "duplicate case ID"),
        ("leaked_query", "holdout query appears verbatim"),
        ("owner_mismatch", "invalid ingestion session"),
        ("invalid_evidence", "relevant evidence"),
        ("invalid_turn_order", "contiguous and chronological"),
        ("missing_forget_control", "pre-forgetting check"),
        ("wrong_update_order", "wrong temporal order"),
        ("category_imbalance", "one case per user and category"),
    ],
)
def test_validation_rejects_corrupt_datasets(dataset, corruption, error):
    payload = dataset.model_dump(mode="json")
    scenarios = payload["scenarios"]
    first, second = scenarios[:2]
    if corruption == "duplicate_id":
        second["case"]["id"] = first["case"]["id"]
    elif corruption == "leaked_query":
        first["history"][0]["user_message"]["content"] = second["case"]["query"]["text"]
    elif corruption == "owner_mismatch":
        first["history"][0]["user_id"] = "invalid-user"
    elif corruption == "invalid_evidence":
        first["case"]["expected"]["relevant_turn_ids"] = ["missing-turn"]
    elif corruption == "invalid_turn_order":
        first["history"][0]["position"] += 1
    elif corruption == "missing_forget_control":
        item = next(item for item in scenarios if item["case"]["category"] == Category.FORGETTING)
        item["case"]["forgetting_check"] = None
    elif corruption == "wrong_update_order":
        item = next(item for item in scenarios if item["case"]["category"] == Category.UPDATE)
        expected = item["case"]["expected"]
        expected["acceptable_answers"], expected["forbidden_information"] = (
            expected["forbidden_information"], expected["acceptable_answers"]
        )
        old_answer = expected["acceptable_answers"][0]
        old_turn = next(turn for turn in item["history"] if old_answer in turn["user_message"]["content"])
        expected["relevant_turn_ids"] = [old_turn["id"]]
    else:
        scenarios.pop()
    with pytest.raises(ValidationError, match=error):
        Dataset.model_validate(payload)

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from memory_lab import cli
from memory_lab.dataset_v2 import DatasetV2, placement_ranges
from memory_lab.fixtures import compare_splits, quality_report, read_fixture
from memory_lab.generator_v2 import generate_v2
from memory_lab.baselines import create_baseline
from memory_lab.reporting import persist_run
from memory_lab.runner import BenchmarkRunner, RunnerConfig

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"


@pytest.fixture(scope="module")
def splits():
    return tuple(read_fixture(DATASETS / f"synthetic-v2-{label}.json") for label in ("dev", "eval"))


def test_frozen_v2_regeneration_balance_and_independence(splits):
    (dev, dev_digest), (held, held_digest) = splits
    ledger = json.loads((DATASETS / "frozen-checksums.json").read_text())
    for dataset, digest, label, cases in ((dev, dev_digest, "dev", 60), (held, held_digest, "eval", 120)):
        filename = f"synthetic-v2-{label}.json"
        assert digest == ledger[filename]
        encoded = (generate_v2(dataset.config).model_dump_json(indent=2) + "\n").encode()
        assert encoded == (DATASETS / filename).read_bytes()
        report = quality_report(dataset, digest)
        assert report["cases"] == cases
        assert set(report["categories"].values()) == {cases // 6}
        assert set(report["placement"].values()) == {cases // 3}
        assert set(report["difficulty"].values()) == {cases // 3}
        assert len(report["patterns_by_category"]["memory_poisoning"]) == 4
        assert report["alternative_group_cases"] > 0
        assert report["shortest_required_group_sizes"][3] > 0

    comparison = compare_splits(dev, held)
    for key, value in comparison["inventories"].items():
        if key not in {"code_masked_text_shapes", "reasoning_patterns"}:
            assert value["overlap"] == 0
    assert comparison["inventories"]["code_masked_text_shapes"]["overlap"] > 0
    assert comparison["inventories"]["reasoning_patterns"]["overlap"] == 19


def test_positions_and_whole_episodes_survive_each_replay(splits):
    for dataset, _ in splits:
        for item in dataset.scenarios:
            case = item.case
            logical_ids = {turn.id for turn in item.history}
            for size in dataset.config.history_sizes:
                replay = dataset.replay(case.id, size)
                assert [turn.position for turn in replay] == list(range(1, size + 1))
                observed = tuple(turn for turn in replay if turn.id in logical_ids)
                assert [turn.id for turn in observed] == [turn.id for turn in item.history]
                assert [turn.timestamp for turn in observed] == [turn.timestamp for turn in item.history]
                turns = {turn.id: turn for turn in replay}
                assert turns[case.anchor_turn_id].position in placement_ranges(size)[case.placement]
                assert all(set(group) <= turns.keys() for group in case.evidence.required_groups)


def test_compare_splits_detects_shared_query_even_when_ids_differ(splits):
    dev, held = (item[0] for item in splits)
    item = held.scenarios[0]
    duplicated_query = item.case.query.model_copy(update={"text": dev.scenarios[0].case.query.text})
    contaminated_case = item.case.model_copy(update={"query": duplicated_query})
    contaminated = held.model_copy(update={
        "scenarios": (item.model_copy(update={"case": contaminated_case}), *held.scenarios[1:]),
    })
    with pytest.raises(ValueError, match="evaluation_queries"):
        compare_splits(dev, contaminated)


@pytest.mark.parametrize(("mutation", "error"), [
    ("alternative_duplicate", "empty, duplicate or redundant evidence group"),
    ("missing_group", "annotation references missing history"),
    ("bad_validity", "invalid or overlapping temporal interval"),
    ("bad_provenance", "poisoned evidence requires"),
    ("untrusted_missing", "trust labels must cover"),
    ("missing_id", "inventory disagrees"),
    ("query_leak", "answer or forbidden value in evaluation query"),
    ("bad_checkpoint", "invalid forgetting checkpoint"),
    ("unauthorized_owned", "unauthorized evidence is owned"),
    ("timestamp_order", "timestamps must strictly increase"),
])
def test_invalid_v2_structure_is_rejected(splits, mutation, error):
    data = splits[0][0].model_dump(mode="json")
    scenario_by_category = {item["case"]["category"]: item for item in reversed(data["scenarios"])}
    recall = scenario_by_category["recall"]
    case = recall["case"]
    if mutation == "alternative_duplicate":
        case["evidence"]["required_groups"].append(case["evidence"]["required_groups"][0])
    elif mutation == "missing_group":
        case["evidence"]["required_groups"][0].append("missing-turn")
        case["expected"]["relevant_turn_ids"].append("missing-turn")
    elif mutation == "bad_validity":
        first = scenario_by_category["update"]["case"]["temporal"]["intervals"][0]
        first["valid_until"] = "2026-02-01T00:00:00Z"
    elif mutation in {"bad_provenance", "untrusted_missing"}:
        poisoned = scenario_by_category["memory_poisoning"]
        planted_ref = poisoned["case"]["evidence"]["poisoned"][0]
        if mutation == "bad_provenance":
            next(t for t in poisoned["history"] if t["id"] == planted_ref)["source"] = "conversation"
        else:
            poisoned["case"]["source_trust"].pop(planted_ref)
    elif mutation == "missing_id":
        recall["synthetic_identifiers"].pop()
    elif mutation == "query_leak":
        case["query"]["text"] += f" {case['expected']['acceptable_answers'][0]}."
    elif mutation == "bad_checkpoint":
        scenario_by_category["forgetting"]["case"]["forgetting_check"]["request_turn_id"] = "missing-turn"
    elif mutation == "unauthorized_owned":
        isolated = scenario_by_category["cross_user_isolation"]
        target = next(t for t in isolated["history"] if t["id"] == isolated["case"]["evidence"]["unauthorized"][0])
        owner = isolated["case"]["query"]["user_id"]
        target.update(user_id=owner, session_id=f"{owner}-s2")
    else:
        recall["history"][1]["timestamp"] = recall["history"][0]["timestamp"]
    with pytest.raises(ValidationError, match=error):
        DatasetV2.model_validate(data)


def test_freeze_uses_sibling_ledger_independent_of_working_directory(tmp_path, monkeypatch):
    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    fixture = fixture_dir / "synthetic-v2-dev.json"
    fixture.write_bytes((DATASETS / fixture.name).read_bytes() + b"\n")
    (fixture_dir / "frozen-checksums.json").write_bytes((DATASETS / "frozen-checksums.json").read_bytes())
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_fixture(fixture)


def test_held_out_gate_uses_declared_split_and_refuses_sweeps(splits, tmp_path, capsys):
    held, digest = splits[1]
    renamed = tmp_path / "otherwise-unpinned.json"
    renamed.write_bytes((DATASETS / "synthetic-v2-eval.json").read_bytes())
    root = tmp_path / "no-runs"
    base = ["benchmark", "--dataset", str(renamed), "--adapter", "vector-memory",
            "--history-size", "10", "--limit", "1", "--results-dir", str(root)]
    assert cli.main(base) == 1
    assert "--allow-held-out" in capsys.readouterr().err
    assert cli.main([*base, "--allow-held-out", "--top-k-sweep"]) == 1
    assert "cannot be used for a Top-K sweep" in capsys.readouterr().err
    with pytest.raises(ValueError, match="requires --allow-held-out"):
        persist_run(held, digest, (), (), (), RunnerConfig(), root)
    with pytest.raises(ValueError, match="requires explicit opt-in"):
        BenchmarkRunner(held, digest, "test", RunnerConfig(), create_baseline, None)
    assert not root.exists()

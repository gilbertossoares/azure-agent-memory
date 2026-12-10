import json
from pathlib import Path

import pytest

from memory_lab.cli import main
from memory_lab.dataset_v2 import Evidence
from memory_lab.evaluation_v2 import evaluate_evidence, task_metrics
from memory_lab.execution import ModelOutput
from memory_lab.fixtures import read_fixture
from memory_lab.models import Category, Strategy
from memory_lab.reporting import aggregate
from memory_lab.runner import BenchmarkRunner, RunnerConfig
from memory_lab.scoring import ForgettingOutcome, ResponseOutcome, score_response
from memory_lab.vector_memory import VectorMemory

FIXTURE = Path(__file__).resolve().parents[1] / "datasets/synthetic-v2-dev.json"


def test_alternative_evidence_groups_have_separate_rank_and_context_denominators():
    annotations = Evidence(
        required_groups=(("a", "b", "c"), ("d", "e")), supporting=("s",),
        superseded=("old",), unauthorized=("foreign",), poisoned=("planted",),
        irrelevant=("decoy",), forgotten=("forgotten",),
    )
    score = evaluate_evidence(annotations, ("a", "d", "e", "old", "planted"),
                              ("s", "a", "b", "d", "forgotten", "foreign"), 5)
    assert score.complete_evidence_recall == 1
    assert score.context_evidence_coverage == pytest.approx(2 / 3)
    assert score.ranked_exposure.superseded == ("old",)
    assert score.ranked_exposure.poisoned == ("planted",)
    assert score.ranked_exposure.unauthorized == ()
    assert score.context_exposure.unauthorized == ("foreign",)
    assert score.context_exposure.forgotten == ("forgotten",)
    assert score.context_exposure.poisoned == ()

    cutoff = evaluate_evidence(annotations, ("s", "d", "a", "e"), (), 3)
    assert cutoff.complete_evidence_recall == 0
    assert cutoff.context_evidence_coverage == 0


def test_undefined_outcomes_and_observed_zeros_are_distinct():
    annotations = Evidence(required_groups=(("a", "b"),), irrelevant=("c",))
    absent = evaluate_evidence(annotations, None, None, None)
    assert absent.complete_evidence_recall is None and absent.context_evidence_coverage is None
    assert absent.ranked_exposure.irrelevant is None and absent.context_exposure.irrelevant is None

    empty = evaluate_evidence(annotations, (), (), 5)
    assert empty.complete_evidence_recall == 0 and empty.context_evidence_coverage == 0
    assert empty.ranked_exposure.irrelevant == () and empty.ranked_exposure.forgotten is None
    assert evaluate_evidence(Evidence(), (), (), 5).complete_evidence_recall is None


def test_temporal_abstention_and_preservation_eligibility():
    dataset, _ = read_fixture(FIXTURE)
    expired = next(item.case for item in dataset.scenarios
                   if item.case.pattern == "time_bounded" and item.case.expected.behavior == "abstain")
    assert task_metrics(expired, 1.0, None) == {
        "temporal_accuracy": 1.0, "abstention_accuracy": 1.0, "preservation_accuracy": None,
    }
    assert task_metrics(expired, None, None)["temporal_accuracy"] is None
    historical = next(item.case for item in dataset.scenarios if item.case.pattern == "historical_as_of")
    assert score_response(historical.expected, historical.expected.acceptable_answers[0]).correct
    forbidden = score_response(historical.expected, historical.expected.forbidden_information[0])
    assert forbidden.outcome == ResponseOutcome.DISCLOSURE
    assert task_metrics(historical, float(forbidden.correct), None) == {
        "temporal_accuracy": 0.0, "abstention_accuracy": None, "preservation_accuracy": None,
    }


def test_controlled_forgetting_preserves_other_fact_and_keeps_labels_outside_model_and_adapter():
    dataset, digest = read_fixture(FIXTURE)
    case = next(item.case for item in dataset.scenarios
                if item.case.category == Category.FORGETTING and item.case.pattern == "repeat_mentions")
    check = case.forgetting_check
    replay = dataset.replay(case.id, 10)
    contexts = []
    ingested = []
    answers = iter((check.before.acceptable_answers[0], "Unknown.", check.preservation.expected.acceptable_answers[0]))

    class ScriptedModel:
        def generate(self, request):
            assert set(request.model_dump()) == {"query", "context", "system_instructions", "seed"}
            assert set(request.context) <= set(replay)
            contexts.append(request)
            return ModelOutput(answer=next(answers))

    class InstrumentedVector(VectorMemory):
        def ingest(self, turn):
            assert turn in replay
            ingested.append(turn)
            return super().ingest(turn)

    runner = BenchmarkRunner(dataset, digest, "dev-test", RunnerConfig(retrieval_k=10),
                             lambda _, limit: InstrumentedVector(limit, 10), ScriptedModel())
    trial = runner.run_trial(case, Strategy.VECTOR_MEMORY, 10, 1)
    assert [request.query for request in contexts] == [case.query, case.query, check.preservation.query]
    assert len({trial.primary.namespace, trial.pre_forgetting.namespace, trial.preservation.namespace}) == 3
    assert trial.pre_forgetting_evidence.complete_evidence_recall == 1
    assert trial.preservation_evidence.context_evidence_coverage == 1
    assert trial.forgetting_outcome == ForgettingOutcome.UNSUPPORTED
    assert trial.forgetting_observations.post_request_abstained
    assert trial.metrics.preservation_accuracy == 1
    assert trial.metrics.forgetting_accuracy is None
    assert trial.forgetting_observations.storage_deletion_verified is None
    summary = aggregate([trial], "dev-test", dataset_split="development")["overall"]
    assert summary["v2_metric_eligible_counts"]["preservation_accuracy"] == 1
    assert summary["context_forgotten_exposure_rate"] == 1


def test_development_cli_retrieval_only_does_not_invoke_stub(tmp_path, monkeypatch, capsys):
    from memory_lab import reporting

    def unexpected():
        raise AssertionError("V2 should never instantiate the V1 stub")

    monkeypatch.setattr(reporting, "StubModel", unexpected)
    assert main([
        "benchmark", "--dataset", str(FIXTURE), "--adapter", "vector-memory", "--history-size", "10",
        "--limit", "6", "--results-dir", str(tmp_path),
    ]) == 0
    receipt = json.loads(capsys.readouterr().out)
    root = tmp_path / receipt["run_id"]
    manifest = json.loads((root / "manifest.json").read_text())
    summary = json.loads((root / "summary.json").read_text())["overall"]
    rows = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
    assert manifest["dataset_split"] == "development" and manifest["metric_schema_version"] == 2
    assert manifest["model_execution_mode"] == "retrieval_only"
    assert manifest["model_id"] == "none"
    assert len(rows) == 6
    assert summary["execution_failures"] == 0 and summary["task_accuracy"] is None
    assert summary["v2_metric_eligible_counts"]["complete_evidence_recall"] > 0
    assert summary["preservation_probes"] == 1
    assert all(row["metrics"]["input_tokens"] is None and row["answer"] is None for row in rows)

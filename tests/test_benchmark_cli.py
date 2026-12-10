import csv
import json
from hashlib import sha256
from pathlib import Path

from memory_lab import cli, reporting
from memory_lab.models import Category
from memory_lab.reporting import RunManifest
from memory_lab.runner import BenchmarkTrial

ROOT = Path(__file__).resolve().parents[1]


def test_run_manifest_trials_and_aggregates(tmp_path, capsys):
    args = [
        "benchmark", "--adapter", "phase2-baselines", "--model", "stub", "--history-size", "10",
        "--limit", "6", "--seed", "73", "--repetitions", "2", "--results-dir", str(tmp_path),
    ]
    assert cli.main(args) == 0
    receipt = json.loads(capsys.readouterr().out)
    directory = tmp_path / receipt["run_id"]
    assert {p.name for p in directory.iterdir()} == {"manifest.json", "trials.jsonl", "summary.json", "metrics.csv"}

    manifest = RunManifest.model_validate_json((directory / "manifest.json").read_bytes())
    assert manifest.run_id == receipt["run_id"]
    assert manifest.dataset_version == 1
    assert manifest.timestamp.tzinfo is not None
    assert manifest.finished_at >= manifest.timestamp
    assert manifest.dataset_sha256 == sha256((ROOT / "datasets/synthetic-v1.json").read_bytes()).hexdigest()
    assert manifest.dataset_seed == 42 and manifest.seed == 73
    assert len(manifest.selected_case_ids) == 6 and manifest.repetitions == 2
    assert manifest.history_sizes == (10,)
    assert manifest.adapters == {"no_memory": "1", "full_history": "1"}
    assert not manifest.application_policies
    assert manifest.model_provider == "local"
    assert manifest.model_id and manifest.model_execution_mode == "stub"
    assert "python" in manifest.environment and manifest.non_empirical
    assert manifest.status == "completed"

    trials = [BenchmarkTrial.model_validate_json(line)
              for line in (directory / "trials.jsonl").read_text().splitlines()]
    assert len(trials) == len({trial.trial_id for trial in trials}) == 24
    assert {trial.category for trial in trials} == set(Category)
    assert {trial.repetition for trial in trials} == {1, 2}
    assert all(trial.metrics.estimated_cost_usd is None for trial in trials)
    probes = [probe.namespace for row in trials for probe in (row.primary, row.pre_forgetting) if probe]
    assert len(probes) == len(set(probes)) == 28

    summary = json.loads((directory / "summary.json").read_text())
    assert summary["non_empirical"]
    assert summary["overall"]["successful_trials"] == 12
    assert summary["overall"]["failed_trials"] == 8
    assert summary["overall"]["inconclusive_trials"] == 2
    assert summary["overall"]["unsupported_trials"] == 2
    assert summary["by_strategy"]["full_history"]["task_accuracy"] == 1
    assert summary["by_strategy"]["no_memory"]["task_accuracy"] == 0.2
    assert summary["by_category"]["forgetting"]["forgetting_denominator"] == 0
    with (directory / "metrics.csv").open() as handle:
        groups = list(csv.DictReader(handle))
    assert len(groups) == 12
    assert sum(int(group["total_trials"]) for group in groups) == 24
    assert all(group["execution_mode"] == "stub" and group["recall_at_k"] == "" for group in groups)
    assert cli.main(["results", "summarize", "--run-id", receipt["run_id"], "--results-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == summary


def test_checksum_validation_and_frozen_fixture(tmp_path, capsys, monkeypatch):
    payload = (ROOT / "datasets/synthetic-v1.json").read_bytes()
    frozen = tmp_path / "synthetic-v1.json"
    frozen.write_bytes(payload)
    monkeypatch.setattr(cli, "DEFAULT_DATASET", frozen)
    assert cli.main(["generate", "--seed", "99"]) == 1
    assert "V1 is frozen" in capsys.readouterr().err
    assert frozen.read_bytes() == payload

    alternate = tmp_path / "alternate.json"
    alternate.write_bytes(payload + b"\n")
    args = ["benchmark", "--adapter", "no-memory", "--history-size", "10", "--limit", "1",
            "--results-dir", str(tmp_path / "runs")]
    assert cli.main([*args, "--dataset", str(alternate), "--dataset-sha256", cli.REFERENCE_SHA256]) == 1
    assert "dataset checksum mismatch" in capsys.readouterr().err
    frozen.write_bytes(payload + b"\n")
    assert cli.main(args) == 1
    assert "frozen V1 dataset checksum mismatch" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_failure_is_persisted_and_shell_status_is_nonzero(tmp_path, capsys, monkeypatch):
    class BrokenModel:
        def generate(self, request):
            raise RuntimeError("controlled failure")

    monkeypatch.setattr(reporting, "StubModel", BrokenModel)
    assert cli.main([
        "benchmark", "--adapter", "no-memory", "--history-size", "10", "--case", "case-001",
        "--results-dir", str(tmp_path),
    ]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "completed_with_errors"
    directory = tmp_path / receipt["run_id"]
    trial = json.loads((directory / "trials.jsonl").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    assert trial["outcome"] == "execution_failure"
    assert trial["primary"]["stages"][-1]["name"] == "cleanup"
    assert trial["metrics"]["input_tokens"] is None
    assert summary["overall"]["execution_failures"] == 1
    assert summary["overall"]["task_accuracy"] is None


def test_vector_cli_three_controls_and_reuse(tmp_path, capsys):
    base = ["benchmark", "--history-size", "10", "--limit", "6", "--results-dir", str(tmp_path)]
    assert cli.main([*base, "--adapter", "all-baselines", "--top-k", "5"]) == 0
    comparison_id = json.loads(capsys.readouterr().out)["run_id"]
    comparison = json.loads((tmp_path / comparison_id / "summary.json").read_text())
    assert set(comparison["by_strategy"]) == {"full_history", "no_memory", "vector_memory"}
    assert comparison["overall"]["total_trials"] == 18
    assert comparison["by_strategy"]["full_history"]["post_request_retention_rate"] == 1
    assert comparison["by_strategy"]["no_memory"]["post_request_retention_rate"] is None
    assert comparison["by_strategy"]["vector_memory"]["retrieval_metric_eligible_counts"]["mrr_at_k"] == 4

    assert cli.main([*base, "--adapter", "vector-memory", "--top-k", "5"]) == 0
    source_id = json.loads(capsys.readouterr().out)["run_id"]
    sweep = [*base, "--adapter", "vector-memory", "--top-k-sweep", "--reuse-run", source_id]
    assert cli.main(sweep) == 0
    run_id = json.loads(capsys.readouterr().out)["run_id"]
    manifest = RunManifest.model_validate_json((tmp_path / run_id / "manifest.json").read_bytes())
    assert manifest.top_k_values == (1, 3, 5, 10, 20)
    assert manifest.reused_top_k_runs == {5: source_id}
    assert manifest.embedding.dimensions == 1024 and manifest.vector_index_type == "IndexFlatIP"
    summary = json.loads((tmp_path / run_id / "summary.json").read_text())
    assert summary["reused_trials"] == 6 and summary["overall"]["total_trials"] == 30
    assert set(summary["by_top_k"]) == {"1", "3", "5", "10", "20"}
    source_trials = (tmp_path / source_id / "trials.jsonl").read_text().splitlines()
    sweep_trials = (tmp_path / run_id / "trials.jsonl").read_text().splitlines()
    assert [line for line in sweep_trials if json.loads(line)["retrieval_k"] == 5] == source_trials
    assert cli.main([*sweep, "--embedding-dimensions", "32"]) == 1
    assert "does not match" in capsys.readouterr().err


def test_phase2_row_parses_without_new_fields():
    trial = BenchmarkTrial.model_validate({
        "run_id": "phase2", "trial_id": "phase2-trial", "case_id": "case-001", "strategy": "no_memory",
        "history_size": 10, "dataset_sha256": cli.REFERENCE_SHA256, "policy_mode": "native",
        "status": "completed", "category": "recall", "user_id": "user-01", "repetition": 1,
        "seed": 1, "outcome": "abstention", "metrics": {"task_accuracy": 0, "input_tokens": 41},
        "response_score": {"outcome": "abstention", "correct": False},
        "primary": {"namespace": "phase2-primary", "status": "completed", "stages": []},
    })
    assert trial.artifact_schema_version == 1
    assert trial.metrics.task_accuracy == 0
    assert trial.metrics.ndcg_at_k is None
    assert trial.forgetting_observations is None
    assert trial.primary.vector_search is None

import json

import httpx2 as httpx
import pytest

from memory_lab import calibration
from memory_lab.azure_providers import AZURE_SYSTEM_INSTRUCTIONS
from memory_lab.cli import main
from memory_lab.fixtures import DEFAULT_DEV, DEFAULT_HELD_OUT
from memory_lab.reporting import RunManifest
from memory_lab.runner import BenchmarkTrial
from test_azure_providers import chat_completion, embed_completion, mock_client


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://mock-resource.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "mock-chat")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "mock-embedding")
    monkeypatch.setenv("AZURE_OPENAI_AUTH_MODE", "api-key")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "never-printed")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_MODEL_VERSION", "fixture-1")


@pytest.fixture
def mock_requests(monkeypatch, configured):
    calls = []

    def respond(req):
        body = json.loads(req.content)
        path = req.url.path
        assert path.startswith("/openai/v1/")
        calls.append((path, body))
        if path.endswith("/chat/completions"):
            answer = chat_completion(content="Unknown.")
            if "store" in body:
                assert set(body) == {"model", "messages", "max_completion_tokens", "temperature", "store"}
            else:
                assert set(body) == {"model", "messages", "max_completion_tokens"}
            assert all(set(message) == {"role", "content"} for message in body["messages"])
            return httpx.Response(200, json=answer)
        assert path.endswith("/embeddings")
        return httpx.Response(200, json=embed_completion([[2, 1] for _ in body["input"]]))

    monkeypatch.setattr(calibration, "create_client", lambda *_: mock_client(respond))
    return calls


def bench(dataset=DEFAULT_DEV, adapter="all-baselines"):
    return ["benchmark", "--dataset", str(dataset), "--adapter", adapter, "--model", "azure-openai",
            "--history-size", "10", "--limit", "6"]


def test_offline_plan_and_local_provider_check_never_construct_sdk(configured, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(calibration, "create_client", lambda *_: pytest.fail("constructed a provider"))
    check = ["providers", "check", "--provider", "azure-openai"]
    assert main(check) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["live_executed"] is False
    assert "never-printed" not in json.dumps(report)
    candidate = tmp_path / "candidate.json"
    assert main([*bench(), "--embedding-provider", "azure-openai", "--dry-run",
                 "--allow-external", "--write-candidate", str(candidate)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["primary_trials"] == 18 and plan["before_forgetting_probes"] == plan["preservation_probes"] == 3
    assert plan["generation_requests_before_retries"] == 24
    assert plan["embedding_requests_cold_before_retries"] == 84
    assert plan["estimated_cold_cost_before_retries"] is None
    assert main(["configuration", "verify", "--file", str(candidate)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["state"] == "candidate" and record["configuration"]["lockfile_sha256"]
    assert "never-printed" not in candidate.read_text()
    assert main(bench()) == 1
    assert "--allow-external" in capsys.readouterr().err


def test_external_held_out_needs_separate_flag_and_remains_blocked(configured, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(calibration, "create_client", lambda *_: pytest.fail("constructed a provider"))
    args = [*bench(DEFAULT_HELD_OUT), "--allow-external", "--results-dir", str(tmp_path / "runs")]
    assert main(args) == 1 and "--allow-held-out" in capsys.readouterr().err
    assert main([*args, "--allow-held-out"]) == 1 and "only on the development split" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_explicit_mock_connectivity_makes_one_request_per_endpoint(mock_requests, capsys):
    assert main(["providers", "check", "--provider", "azure-openai", "--live", "--embedding-dimensions", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(mock_requests) == 2
    assert report["deployments"]["generation"]["deployment_accessible"]
    assert report["deployments"]["embedding"]["embedding_dimensions"] == 2


def test_minimal_profile_is_consistent_in_connectivity_and_benchmark(mock_requests, tmp_path, capsys):
    profile = ["--generation-profile", "minimal"]
    assert main(["providers", "check", "--provider", "azure-openai", "--live", "--embedding-dimensions", "2",
                 *profile]) == 0
    report = json.loads(capsys.readouterr().out)
    assert mock_requests[0][1] == {
        "model": "mock-chat", "messages": [{"role": "user", "content": "Reply only with OK."}],
        "max_completion_tokens": 512,
    }
    assert len(mock_requests) == 2
    assert main([*bench(adapter="no-memory"), *profile, "--allow-external", "--max-trials", "1",
                 "--results-dir", str(tmp_path)]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "budget_exhausted"
    manifest = RunManifest.model_validate_json((tmp_path / receipt["run_id"] / "manifest.json").read_bytes())
    assert manifest.provider_configuration["generation"] == report["generation"]
    probe, benchmark = mock_requests[0][1], mock_requests[2][1]
    assert benchmark["messages"][0] == {"role": "system", "content": AZURE_SYSTEM_INSTRUCTIONS}
    assert {k: v for k, v in probe.items() if k != "messages"} == {
        k: v for k, v in benchmark.items() if k != "messages"
    }


def test_empirical_smoke_artifacts_with_mocked_sdk_and_validated_freeze(mock_requests, tmp_path, capsys):
    args = [*bench(), "--embedding-provider", "azure-openai", "--embedding-dimensions", "2",
            "--results-dir", str(tmp_path)]
    candidate = tmp_path / "candidate.json"
    assert main([*args, "--dry-run", "--write-candidate", str(candidate)]) == 0
    capsys.readouterr()
    assert main([*args, "--allow-external"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    saved = tmp_path / receipt["run_id"]
    manifest = RunManifest.model_validate_json((saved / "manifest.json").read_bytes())
    rows = [BenchmarkTrial.model_validate_json(line) for line in (saved / "trials.jsonl").read_text().splitlines()]
    summary = json.loads((saved / "summary.json").read_text())
    assert manifest.dataset_split == "development" and manifest.model_execution_mode == "azure-openai"
    assert manifest.metric_schema_version == 3 and manifest.artifact_schema_version == 4
    assert manifest.provider_usage["provider_requests"] == len(mock_requests) == 108
    assert manifest.provider_usage["actual_generation_input_tokens"] == 20 * 24
    assert manifest.provider_usage["actual_generation_cached_tokens"] == 4 * 24
    assert manifest.provider_usage["actual_embedding_tokens"] == 3 * 84
    assert manifest.provider_usage["estimated_actual_spend"] is None
    assert len(rows) == 18 and sum(row.preservation is not None for row in rows) == 3
    assert summary["overall"]["task_accuracy_denominator"] == 15
    assert summary["overall"]["synthetic_input_tokens_mean"] is None
    assert summary["groups"][0]["required_evidence_count"] is not None
    assert (saved / "provider_attempts.jsonl").read_text().count("\n") == 108
    assert "never-printed" not in (saved / "manifest.json").read_text()
    frozen = tmp_path / "frozen.json"
    assert main(["configuration", "freeze", "--candidate", str(candidate), "--development-run", receipt["run_id"],
                 "--results-dir", str(tmp_path), "--output", str(frozen)]) == 0
    capsys.readouterr()
    assert main(["configuration", "verify", "--file", str(frozen)]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["state"] == "frozen"
    assert record["development_observations"]["returned_models"]["generation"] == ["gpt-4.1-mini-2025-04-14"]
    record["configuration"]["context_budget_turns"] = 6
    frozen.write_text(json.dumps(record))
    assert main(["configuration", "verify", "--file", str(frozen)]) == 1
    assert "digest mismatch" in capsys.readouterr().err


def test_request_budget_persists_completed_and_incomplete_work(mock_requests, tmp_path, capsys):
    assert main([*bench(adapter="no-memory"), "--allow-external", "--max-provider-requests", "1",
                 "--results-dir", str(tmp_path)]) == 1
    receipt = json.loads(capsys.readouterr().out)
    saved = tmp_path / receipt["run_id"]
    manifest = RunManifest.model_validate_json((saved / "manifest.json").read_bytes())
    assert len(mock_requests) == 1 and manifest.status == "budget_exhausted"
    assert manifest.persisted_primary_trials == 1 and manifest.planned_primary_trials == 6
    assert manifest.incomplete_trial["first_provider_attempt_offset"] == 1
    assert (saved / "trials.jsonl").read_text().count("\n") == 1
    assert json.loads((saved / "summary.json").read_text())["run_status"] == "budget_exhausted"


def test_embeddings_and_generation_can_be_selected_independently(mock_requests, tmp_path, capsys):
    assert main(["benchmark", "--dataset", str(DEFAULT_DEV), "--adapter", "vector-memory", "--model", "retrieval-only",
                 "--embedding-provider", "azure-openai", "--embedding-dimensions", "2", "--history-size", "10",
                 "--limit", "1", "--allow-external", "--results-dir", str(tmp_path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["execution_mode"] == "retrieval_only"
    assert len(mock_requests) == 11 and all(path.endswith("/embeddings") for path, _ in mock_requests)


def test_keyboard_interruption_keeps_usage_and_pending_trial(configured, monkeypatch, tmp_path, capsys):
    requests = []

    def respond(_):
        requests.append(1)
        if len(requests) == 2:
            raise KeyboardInterrupt
        return httpx.Response(200, json=chat_completion(content="Unknown."))

    monkeypatch.setattr(calibration, "create_client", lambda *_: mock_client(respond))
    assert main([*bench(adapter="no-memory"), "--allow-external", "--results-dir", str(tmp_path)]) == 1
    receipt = json.loads(capsys.readouterr().out)
    saved = tmp_path / receipt["run_id"]
    manifest = RunManifest.model_validate_json((saved / "manifest.json").read_bytes())
    summary = json.loads((saved / "summary.json").read_text())
    assert manifest.status == "interrupted" and manifest.persisted_primary_trials == 1
    assert manifest.incomplete_trial is not None
    assert manifest.provider_usage["actual_generation_input_tokens"] is None
    assert summary["provider_usage_all_attempts"]["provider_requests"] == 2
    attempts = [json.loads(line) for line in (saved / "provider_attempts.jsonl").read_text().splitlines()]
    assert attempts[1]["error"] == "request interrupted"

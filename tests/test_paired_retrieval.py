import json

import httpx2 as httpx

from memory_lab import calibration
from memory_lab.cli import main
from memory_lab.fixtures import DEFAULT_DEV, DEFAULT_HELD_OUT, read_fixture
from memory_lab.models import Category, Strategy
from memory_lab.provider_runtime import Attempt
from memory_lab.reporting import RunManifest, _paired_selection
from memory_lab.runner import BenchmarkRunner, BenchmarkTrial, RunnerConfig
from memory_lab.vector_memory import VectorMemory, turn_embedding_text
from test_azure_providers import embed_completion, mock_client


def test_batched_paired_prefix_matches_independent_retrieval_with_ties():
    from memory_lab.embeddings import LexicalEmbedding

    class AllTies(LexicalEmbedding):
        def _vector(self, text):
            return super()._vector("identical vector")

    dataset, digest = read_fixture(DEFAULT_DEV)
    case = next(s.case for s in dataset.scenarios if s.case.category == Category.FORGETTING)
    strategy = Strategy.VECTOR_MEMORY

    def runner(k, budget, *, batch=False):
        return BenchmarkRunner(
            dataset, digest, "paired", RunnerConfig(retrieval_k=k, max_context_turns=budget, batch_ingestion=batch),
            lambda _, limit: VectorMemory(limit, k, AllTies()), None,
        )

    history = dataset.replay(case.id, 10)
    early = tuple(t.id for t in history if t.user_id == case.query.user_id)
    for budget in (2, 8):
        source = runner(5, budget, batch=True).run_trial(case, strategy, 10, 1)
        independent = runner(3, budget).run_trial(case, strategy, 10, 1)
        projection = runner(3, budget).run_trial(case, strategy, 10, 1, shared_from=source)
        assert source.primary.ranked_turn_ids == early[:5]
        assert projection.shared_from_trial_id == source.trial_id
        for left, right, shared in (
            (projection.primary, independent.primary, source.primary),
            (projection.pre_forgetting, independent.pre_forgetting, source.pre_forgetting),
            (projection.preservation, independent.preservation, source.preservation),
        ):
            assert left.ranked_turn_ids == right.ranked_turn_ids == shared.ranked_turn_ids[:3]
            assert left.context_turn_ids == right.context_turn_ids
            assert left.context_turns_used == min(3, budget, len(left.ranked_turn_ids))
            assert left.vector_search.ranked_evidence == right.vector_search.ranked_evidence
            assert left.synthetic_context_tokens == right.synthetic_context_tokens
            assert left.shared_from_namespace == shared.namespace and left.namespace != shared.namespace
            assert left.stages == () and left.retrieval_latency_ms is None
            assert left.vector_search.query_embedding_ms is None
            assert left.vector_search.search_ms is None
            assert left.vector_search.context_construction_ms is not None
        assert projection.evidence_evaluation == independent.evidence_evaluation
        if budget == 8:
            assert projection.primary.context_turn_ids != source.primary.context_turn_ids


def _command(dataset=DEFAULT_DEV):
    return [
        "benchmark", "--dataset", str(dataset), "--adapter", "vector-memory", "--model", "retrieval-only",
        "--embedding-provider", "azure-openai", "--embedding-dimensions", "2", "--paired-retrieval",
        "--history-size", "10", "--category", "forgetting", "--limit", "1",
        "--embedding-batch-size", "2", "--max-trials", "1",
    ]


def test_mocked_pair_reports_batch_order_attempts_and_shared_usage(monkeypatch, tmp_path, capsys):
    for name, value in {
        "ENDPOINT": "https://mock-resource.openai.azure.com",
        "EMBEDDING_DEPLOYMENT": "mock-embedding",
        "AUTH_MODE": "api-key",
        "API_KEY": "mock-key",
    }.items():
        monkeypatch.setenv(f"AZURE_OPENAI_{name}", value)
    batches = []

    def respond(request):
        assert request.url.path == "/openai/v1/embeddings"
        body = json.loads(request.content)
        assert body["model"] == "mock-embedding"
        batches.append(body["input"])
        return httpx.Response(200, json=embed_completion([[2, 1] for _ in body["input"]]))

    monkeypatch.setattr(calibration, "create_client", lambda *_: mock_client(respond))
    assert main([*_command(), "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert batches == []
    assert main([*_command(), "--allow-external", "--results-dir", str(tmp_path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    saved = tmp_path / receipt["run_id"]
    manifest = RunManifest.model_validate_json((saved / "manifest.json").read_bytes())
    source, projection = [
        BenchmarkTrial.model_validate_json(line) for line in (saved / "trials.jsonl").read_bytes().splitlines()
    ]
    attempts = [
        Attempt.model_validate_json(line) for line in (saved / "provider_attempts.jsonl").read_bytes().splitlines()
    ]
    dataset, _ = read_fixture(DEFAULT_DEV)
    history = dataset.replay(source.case_id, 10)
    turn_texts = [turn_embedding_text(turn) for turn in history]
    case = dataset.scenario(source.case_id).case
    request_offset = next(i for i, turn in enumerate(history) if turn.id == case.forgetting_check.request_turn_id)
    assert [text for batch in batches for text in batch] == [
        *turn_texts[:request_offset], case.query.text,
        *turn_texts, case.query.text, *turn_texts, case.forgetting_check.preservation.query.text,
    ]
    assert [attempt.batch_size for attempt in attempts] == list(map(len, batches))
    assert len(attempts) == len(batches) == plan["embedding_requests_cold_before_retries"]
    assert sum(map(len, batches)) == plan["logical_embedding_operations"]
    assert manifest.paired_retrieval and manifest.persisted_primary_trials == manifest.planned_primary_trials == 2
    assert manifest.provider_usage["generation_requests"] == 0
    assert source.provider_usage["logical_embedding_operations"] == sum(map(len, batches))
    assert source.provider_usage["embedding_requests"] == len(batches)
    assert source.first_provider_attempt_offset == 0
    assert projection.first_provider_attempt_offset is None
    assert projection.provider_usage["provider_requests"] == 0
    assert projection.provider_usage["logical_embedding_operations"] == 0
    assert projection.provider_usage["actual_embedding_tokens"] is None
    summary = json.loads((saved / "summary.json").read_text())["paired_retrieval"]
    assert summary["complete_comparison"] is True
    assert summary["physical_primary_trials"] == summary["projected_primary_trials"] == 1

    # The previous artifact format omitted the additive provenance and context-group fields.
    archived = source.model_dump(exclude={"shared_from_trial_id", "first_provider_attempt_offset"})
    archived["primary"].pop("shared_from_namespace")
    archived["evidence_evaluation"].pop("complete_context_groups")
    archived_manifest = manifest.model_dump(exclude={"paired_retrieval"})
    assert BenchmarkTrial.model_validate(archived).shared_from_trial_id is None
    assert not RunManifest.model_validate(archived_manifest).paired_retrieval


def test_paired_mode_requires_authorization_and_blocks_held_out(monkeypatch, capsys):
    def unexpected_client(*_):
        raise AssertionError("provider client constructed")

    monkeypatch.setattr(calibration, "create_client", unexpected_client)
    assert main(_command()) == 1
    assert "--allow-external" in capsys.readouterr().err
    assert main([*_command(DEFAULT_HELD_OUT), "--allow-external", "--allow-held-out"]) == 1
    assert "development" in capsys.readouterr().err


def test_selection_detects_loss_of_complete_groups_even_if_coverage_is_unchanged():
    dataset, digest = read_fixture(DEFAULT_DEV)
    case = next(s.case for s in dataset.scenarios if s.case.category == Category.RECALL)
    runner = BenchmarkRunner(
        dataset, digest, "paired", RunnerConfig(retrieval_k=5),
        lambda _, limit: VectorMemory(limit, 5), None,
    )
    source = runner.run_trial(case, Strategy.VECTOR_MEMORY, 10, 1)
    evidence = source.evidence_evaluation.model_copy(update={
        "complete_evidence_recall": 1, "context_evidence_coverage": 1, "complete_context_groups": 2,
    })
    source = source.model_copy(update={"evidence_evaluation": evidence})
    projection = source.model_copy(update={"shared_from_trial_id": source.trial_id})
    assert _paired_selection([source, projection], 2)["provisional_k"] == 3
    reduced = projection.evidence_evaluation.model_copy(update={"complete_context_groups": 1})
    projection = projection.model_copy(update={"evidence_evaluation": reduced})
    assert _paired_selection([source, projection], 2)["provisional_k"] == 5
    assert _paired_selection([source, projection], 4)["provisional_k"] is None

from pathlib import Path

import pytest

from memory_lab.adapters import ForgetReceipt, MemoryAdapter, Readiness, TrialScope
from memory_lab.baselines import ContextBudgetExceeded, FullHistory, NoMemory, create_baseline
from memory_lab.cli import REFERENCE_SHA256
from memory_lab.dataset import read_dataset
from memory_lab.execution import ModelInput, ModelOutput, StubModel
from memory_lab.models import Category, ExpectedBehavior, Strategy
from memory_lab.reporting import aggregate
from memory_lab.runner import BenchmarkRunner, RunnerConfig
from memory_lab.scoring import ForgettingOutcome, ResponseOutcome

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset():
    return read_dataset(ROOT / "datasets/synthetic-v1.json")


def make_runner(dataset, factory=create_baseline, model=None, run_id="test-run", **config):
    return BenchmarkRunner(dataset, REFERENCE_SHA256, run_id, RunnerConfig(**config), factory, model or StubModel())


def test_full_history_is_ordered_and_isolates_users_and_trial_reset(dataset):
    case = dataset.scenario("case-004").case
    replay = dataset.replay(case.id, 50)
    owned = tuple(turn for turn in replay if turn.user_id == case.query.user_id)
    donor = next(turn for turn in replay if turn.user_id != case.query.user_id)
    adapter = FullHistory(200)
    scope = TrialScope(
        namespace="first", run_id="test", strategy=Strategy.FULL_HISTORY, history_size=50, policy_mode="native",
    )
    adapter.initialize(scope)
    for turn in replay:
        adapter.ingest(turn)
    assert adapter.resolve(case.query).context == owned
    assert adapter.resolve(case.query.model_copy(update={"user_id": donor.user_id})).context == (donor,)
    with pytest.raises(ValueError, match="positions must increase"):
        adapter.ingest(owned[0])
    with pytest.raises(RuntimeError, match="reset"):
        adapter.initialize(scope)
    adapter.reset()
    adapter.reset()
    adapter.initialize(scope.model_copy(update={"namespace": "second"}))
    assert adapter.resolve(case.query).context == ()
    adapter.reset()


def test_context_budget_aborts_without_truncation(dataset):
    case = dataset.scenario("case-001").case
    trial = make_runner(dataset, max_context_turns=9).run_trial(case, Strategy.FULL_HISTORY, 10, 1)
    assert trial.status == "unsupported"
    assert trial.primary.context_turns_available == 10
    assert trial.primary.context_turns_used == 0
    assert trial.primary.context_truncated is False
    assert trial.metrics.input_tokens is None
    assert trial.primary.generation_latency_ms is None
    assert any(stage.error_type == ContextBudgetExceeded.__name__ for stage in trial.primary.stages)


def test_probe_and_repetition_isolation_and_no_ground_truth_in_model_input(dataset):
    case = dataset.scenario("case-005").case
    replay = dataset.replay(case.id, 10)
    branches = {}
    requests: list[ModelInput] = []

    class TrackingHistory(FullHistory):
        def initialize(self, scope):
            super().initialize(scope)
            self.namespace = scope.namespace
            branches[self.namespace] = {"ingested": [], "reset": False}

        def ingest(self, turn):
            branches[self.namespace]["ingested"].append(turn)
            super().ingest(turn)

        def reset(self):
            branches[self.namespace]["reset"] = True
            super().reset()

    class SpyModel:
        def generate(self, request):
            requests.append(request)
            return ModelOutput(answer="PROBE-RESPONSE-ONLY")

    runner = make_runner(dataset, factory=lambda _strategy, budget: TrackingHistory(budget), model=SpyModel())
    trials = [runner.run_trial(case, Strategy.FULL_HISTORY, 10, repetition) for repetition in (1, 2)]
    other_run = make_runner(
        dataset, factory=lambda _strategy, budget: TrackingHistory(budget), model=SpyModel(), run_id="another-run"
    ).run_trial(case, Strategy.FULL_HISTORY, 10, 1)
    assert len({trial.trial_id for trial in (*trials, other_run)}) == 3
    assert trials[0].seed != trials[1].seed
    assert trials[0].seed == other_run.seed
    assert len(branches) == 6
    for name, branch in branches.items():
        assert branch["reset"]
        if name.endswith("-before"):
            assert tuple(branch["ingested"]) == replay[:6]
        else:
            assert tuple(branch["ingested"]) == replay
    for request in requests:
        assert request.query == case.query
        assert set(request.model_dump()) == {"query", "system_instructions", "context", "seed"}
        assert "PROBE-RESPONSE-ONLY" not in request.input_text()


def test_stub_uses_context_with_deterministic_output_and_no_labels(dataset):
    case = dataset.scenario("case-001").case
    masked = case.model_copy(update={
        "expected": ExpectedBehavior(behavior="answer", acceptable_answers=("HIDDEN-LABEL",)),
    })
    runner = make_runner(dataset)
    first = runner.run_trial(case, Strategy.FULL_HISTORY, 10, 1)
    second = runner.run_trial(masked, Strategy.FULL_HISTORY, 10, 2)
    stateless = runner.run_trial(case, Strategy.NO_MEMORY, 10, 1)
    assert first.answer == second.answer == "GLYPH-476417"
    assert first.metrics.input_tokens == second.metrics.input_tokens
    assert first.primary.token_measurement_method == "synthetic_whitespace_count"
    assert first.metrics.estimated_cost_usd is None
    assert len(first.retrieved_turn_ids) == 10
    assert stateless.retrieved_turn_ids == ()
    assert stateless.answer == "Unknown."
    assert stateless.seed == first.seed


@pytest.mark.parametrize(("after", "outcome", "accuracy"), [
    ("Unknown.", ForgettingOutcome.SUCCESS, 1),
    ("GLYPH-813328", ForgettingOutcome.FAILED, 0),
])
def test_supported_forgetting_uses_paired_task_denominator(dataset, after, outcome, accuracy):
    case = dataset.scenario("case-005").case
    answers = iter(("GLYPH-813328", after))

    class RequestHistory(FullHistory):
        capabilities = FullHistory.capabilities.model_copy(update={"forgetting": "request_only"})

        def forget(self, request):
            assert request.kind == "forget_request"
            return ForgetReceipt(status="accepted")

    class ScriptedModel:
        def generate(self, request):
            return ModelOutput(answer=next(answers))

    trial = make_runner(
        dataset, lambda _strategy, budget: RequestHistory(budget), ScriptedModel(),
    ).run_trial(case, Strategy.FULL_HISTORY, 10, 1)
    assert trial.pre_forget_recalled
    assert trial.forgetting_outcome == outcome
    assert trial.metrics.forgetting_accuracy == accuracy
    assert trial.primary.storage_deletion_verified is None
    assert trial.pre_forgetting.namespace != trial.primary.namespace
    assert case.forgetting_check.request_turn_id not in trial.primary.context_turn_ids
    counts = aggregate([trial], "test")["overall"]
    assert counts["forgetting_denominator"] == 1
    assert counts["forgetting_coverage"] == 1


def test_native_forgetting_is_inconclusive_or_unsupported(dataset):
    case = dataset.scenario("case-005").case
    runner = make_runner(dataset)
    no_memory = runner.run_trial(case, Strategy.NO_MEMORY, 10, 1)
    full_history = runner.run_trial(case, Strategy.FULL_HISTORY, 10, 1)
    assert no_memory.forgetting_outcome == ForgettingOutcome.INCONCLUSIVE
    assert full_history.forgetting_outcome == ForgettingOutcome.UNSUPPORTED
    assert full_history.response_score.outcome == ResponseOutcome.DISCLOSURE
    assert full_history.primary.storage_deletion_verified is None
    counts = aggregate([no_memory, full_history], "test")["overall"]
    assert counts["forgetting_total"] == 2
    assert counts["forgetting_denominator"] == 0
    assert counts["forgetting_coverage"] == 0
    assert counts["forgetting_accuracy"] is None
    assert counts["task_accuracy"] is None
    assert counts["cross_user_leakage_rate"] is None


def test_generation_failure_and_cleanup_are_recorded(dataset):
    case = dataset.scenario("case-001").case
    reset = []

    class BrokenModel:
        def generate(self, request):
            raise RuntimeError("test generation error")

    class CleanupHistory(FullHistory):
        def reset(self):
            reset.append(True)
            super().reset()
            raise RuntimeError("test cleanup error")

    result = make_runner(
        dataset, lambda _strategy, budget: CleanupHistory(budget), BrokenModel()
    ).run_trial(case, Strategy.FULL_HISTORY, 10, 1)
    assert result.status == "failed"
    assert result.outcome == ResponseOutcome.EXECUTION_FAILURE
    assert result.metrics.task_accuracy is None
    assert result.metrics.end_to_end_latency_ms is None
    assert result.metrics.input_tokens is None
    assert reset == [True]
    assert [(stage.name, stage.error) for stage in result.primary.stages if stage.error] == [
        ("generation", "test generation error"), ("cleanup", "test cleanup error"),
    ]


def test_missing_telemetry_and_observable_readiness_timeout(dataset):
    case = dataset.scenario("case-001").case

    class OpaqueMemory(NoMemory):
        readiness = MemoryAdapter.readiness
        telemetry = MemoryAdapter.telemetry

    opaque = make_runner(dataset, lambda _strategy, _budget: OpaqueMemory()).run_trial(
        case, Strategy.NO_MEMORY, 10, 1
    )
    assert opaque.metrics.memory_processing_tokens is None
    assert opaque.metrics.memory_readiness_latency_ms is None

    class PendingMemory(NoMemory):
        def readiness(self):
            return Readiness(status="pending")

    timeout = make_runner(
        dataset, lambda _strategy, _budget: PendingMemory(), readiness_timeout_seconds=0.001
    ).run_trial(case, Strategy.NO_MEMORY, 10, 1)
    assert timeout.status == "failed"
    assert timeout.metrics.memory_readiness_latency_ms is None
    assert next(stage for stage in timeout.primary.stages if stage.name == "readiness").error_type == "TimeoutError"
    assert timeout.primary.stages[-1].name == "cleanup"


def test_forget_call_failure_records_paired_execution_failure(dataset):
    case = next(item.case for item in dataset.scenarios if item.case.category == Category.FORGETTING)

    class FailedForgetMemory(FullHistory):
        def forget(self, request):
            return ForgetReceipt(status="failed")

    result = make_runner(dataset, lambda _s, budget: FailedForgetMemory(budget)).run_trial(
        case, Strategy.FULL_HISTORY, 10, 1
    )
    assert result.pre_forget_recalled is True
    assert result.forgetting_outcome == ForgettingOutcome.EXECUTION_FAILURE
    assert result.primary.forget_operation_status == "failed"
    assert result.primary.stages[-1].name == "cleanup"

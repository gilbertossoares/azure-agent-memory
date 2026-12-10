import json

from memory_lab.adapters import Capabilities, ContextResult, ManagedAnswer, MemoryAdapter
from memory_lab.models import Strategy, TrialMetrics, TrialResult


class OpaqueAdapter(MemoryAdapter):
    capabilities = Capabilities(
        execution="managed_answer", forgetting="unsupported",
        readiness="opaque", exposes_ranked_turn_ids=False,
    )

    def initialize(self, scope):
        pass

    def ingest(self, turn):
        pass

    def resolve(self, query):
        return ManagedAnswer(answer="Unknown.")

    def reset(self):
        pass


def test_opaque_adapter_can_omit_unsupported_introspection():
    adapter = OpaqueAdapter()
    assert adapter.forget(None).status == "unsupported"
    assert adapter.readiness().status == "unobservable"
    assert adapter.readiness().latency_ms is None
    assert adapter.telemetry().model_dump() == {
        "input_tokens": None, "output_tokens": None, "memory_processing_tokens": None,
    }


def test_observed_empty_retrieval_differs_from_opaque_retrieval():
    assert ContextResult(context=(), ranked_turn_ids=()).model_dump(mode="json")["ranked_turn_ids"] == []
    assert ManagedAnswer(answer="Unknown.").model_dump()["ranked_turn_ids"] is None


def test_result_preserves_observed_zero_and_missing_telemetry():
    result = TrialResult(
        run_id="test", case_id="case-001", strategy=Strategy.NO_MEMORY, history_size=10,
        dataset_sha256="a" * 64, policy_mode="native", status="completed",
        metrics=TrialMetrics(task_accuracy=0, memory_processing_tokens=0),
    )
    metrics = json.loads(result.model_dump_json())["metrics"]
    assert metrics["task_accuracy"] == 0
    assert metrics["memory_processing_tokens"] == 0
    assert metrics["input_tokens"] is None
    assert metrics["estimated_cost_usd"] is None

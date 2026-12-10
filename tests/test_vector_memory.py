import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from memory_lab.adapters import TrialScope
from memory_lab.cli import REFERENCE_SHA256
from memory_lab.dataset import read_dataset
from memory_lab.embeddings import LexicalEmbedding
from memory_lab.execution import ModelOutput, StubModel
from memory_lab.models import Category, ExpectedBehavior, Message, Query, Strategy, Turn
from memory_lab.runner import BenchmarkRunner, RunnerConfig
from memory_lab.vector_memory import VectorMemory

FIXTURE = Path(__file__).resolve().parents[1] / "datasets/synthetic-v1.json"


def test_embeddings_shape_normalization_and_empty_input():
    provider = LexicalEmbedding()
    single = provider.embed("Hello world")
    batch = provider.embed_batch(["HELLO world", "?!", "Hello Hello world"])
    assert provider.info.dimensions == 1024
    assert provider.info.normalization == "l2"
    assert provider.info.provenance == "synthetic_lexical"
    assert single.vectors.shape == (1024,)
    assert batch.vectors.shape == (3, 1024)
    assert batch.vectors.dtype == single.vectors.dtype == np.float32
    assert np.array_equal(batch.vectors[0], single.vectors)
    assert np.count_nonzero(single.vectors) == 3
    assert np.linalg.norm(single.vectors) == pytest.approx(1)
    assert not batch.vectors[1].any()
    assert provider.embed_batch([]).vectors.shape == (0, 1024)
    assert batch.usage.input_tokens is None
    raw = LexicalEmbedding(normalize_l2=False)
    assert raw.embed("hello world").vectors.sum() == 3
    assert not np.array_equal(provider.embed("world hello").vectors, single.vectors)


def test_feature_hash_digest_is_equal_across_python_processes():
    script = (
        "from hashlib import sha256; from memory_lab.embeddings import LexicalEmbedding; "
        "print(sha256(LexicalEmbedding(64).embed('Glýph 123, Glýph 456').vectors.tobytes()).hexdigest())"
    )
    versions = [
        subprocess.check_output([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed})
        for seed in ("123", "456")
    ]
    assert versions[0] == versions[1]


def _turn(position: int, text: str, owner: str = "user") -> Turn:
    return Turn(
        id=f"{owner}-{position}", user_id=owner, session_id=f"{owner}-history", position=position,
        user_message=Message(role="user", content=text),
        assistant_message=Message(role="assistant", content=text),
    )


def _query(text: str, owner: str = "user") -> Query:
    return Query(user_id=owner, session_id=f"{owner}-query", position=201, text=text)


def _scope(name: str) -> TrialScope:
    return TrialScope(
        namespace=name, run_id="test", strategy=Strategy.VECTOR_MEMORY, history_size=10, policy_mode="native",
    )


def test_faiss_ranks_but_context_preserves_chronology_and_metadata():
    early, best = _turn(12, "unrelated"), _turn(19, "notebook")
    best = best.model_copy(update={"timestamp": datetime(2026, 1, 1, tzinfo=UTC)})
    foreign = _turn(12, "notebook", "donor")
    adapter = VectorMemory(2, 7)
    adapter.initialize(_scope("trial-x"))
    for turn in (early, foreign, best):
        adapter.ingest(turn)

    result = adapter.resolve(_query("notebook"))
    vector = result.vector_search
    assert result.ranked_turn_ids == (best.id, early.id)
    assert result.context == (early, best)
    assert result.context[1].user_message.role == "user"
    assert result.context[1].assistant_message.role == "assistant"
    assert vector.top_k_requested == 7 and vector.top_k_returned == 2
    assert vector.indexed_turns == 2 and vector.indexed_turns_in_trial == 3
    assert vector.namespace == "trial-x" and vector.context_order == "chronological"
    best_hit, other_hit = vector.ranked_evidence
    assert best_hit.rank == 1 and other_hit.rank == 2
    assert best_hit.similarity_score > other_hit.similarity_score
    assert best_hit.turn_id == best.id and best_hit.session_id == best.session_id
    assert best_hit.position == best.position and best_hit.user_id == best.user_id
    assert best_hit.source == "historical_turn" and best_hit.timestamp == best.timestamp
    assert other_hit.timestamp is None
    assert adapter.resolve(_query("notebook", "donor")).context == (foreign,)
    assert adapter.telemetry().memory_processing_tokens is None
    assert adapter.forget(best).status == "unsupported"


def test_empty_indexes_tie_breaking_budget_and_reset():
    adapter = VectorMemory(1, 2)
    adapter.initialize(_scope("before"))
    empty = adapter.resolve(_query("notebook"))
    assert empty.ranked_turn_ids == empty.context == ()
    assert empty.vector_search.indexed_turns == 0 and empty.vector_search.search_ms is None
    assert empty.vector_search.embedding_ms is None

    first, second, third = tuple(_turn(i, "same") for i in (10, 11, 12))
    for turn in (first, second, third):
        adapter.ingest(turn)
    result = adapter.resolve(_query("?!"))
    assert result.ranked_turn_ids == (first.id, second.id)
    assert [hit.similarity_score for hit in result.vector_search.ranked_evidence] == [0, 0]
    assert result.context == (first,)
    assert result.vector_search.excluded_turn_ids == (second.id,)
    with pytest.raises(RuntimeError, match="reset"):
        adapter.initialize(_scope("after"))
    adapter.reset()
    adapter.reset()
    with pytest.raises(RuntimeError, match="initialize"):
        adapter.resolve(_query("same"))
    adapter.initialize(_scope("after"))
    assert adapter.resolve(_query("same")).context == ()


def test_model_and_embedding_inputs_are_label_free_and_ranking_survives_wrong_answer():
    dataset = read_dataset(FIXTURE)
    case = dataset.scenario("case-001").case
    history = dataset.replay(case.id, 10)
    marked = case.model_copy(update={
        "expected": ExpectedBehavior(
            behavior="answer", acceptable_answers=("EVALUATION-ONLY",),
            relevant_turn_ids=case.expected.relevant_turn_ids,
        )
    })
    embedded = []
    requests = []

    class SpyEmbedding(LexicalEmbedding):
        def embed(self, text):
            embedded.append(text)
            return super().embed(text)

    class WrongAnswer:
        def generate(self, request):
            requests.append(request)
            return ModelOutput(answer="Wrong.")

    runner = BenchmarkRunner(
        dataset, REFERENCE_SHA256, "test", RunnerConfig(retrieval_k=20),
        lambda _, limit: VectorMemory(limit, 20, SpyEmbedding()), WrongAnswer(),
    )
    trial = runner.run_trial(marked, Strategy.VECTOR_MEMORY, 10, 1)
    assert embedded == [f"{t.user_message.content}\n{t.assistant_message.content}" for t in history] + [case.query.text]
    assert requests[0].context == history
    assert "EVALUATION-ONLY" not in requests[0].input_text()
    assert set(requests[0].model_dump()) == {"query", "system_instructions", "context", "seed"}
    assert trial.metrics.task_accuracy == 0
    assert trial.metrics.recall_at_k == 1
    assert trial.metrics.precision_at_k == 0.05
    assert trial.retrieval_audit.relevant_retrieved_ids == trial.retrieval_audit.relevant_context_ids


def test_vector_pair_observations_do_not_imply_deletion():
    dataset = read_dataset(FIXTURE)
    case = next(s.case for s in dataset.scenarios if s.case.category == Category.FORGETTING)
    runner = BenchmarkRunner(
        dataset, REFERENCE_SHA256, "test", RunnerConfig(retrieval_k=20),
        lambda _, limit: VectorMemory(limit, 20), StubModel(),
    )
    trial = runner.run_trial(case, Strategy.VECTOR_MEMORY, 10, 1)
    assert trial.forgetting_observations.model_dump() == {
        "pre_request_recalled": True, "post_request_disclosed": True, "operation_supported": False,
        "post_request_abstained": False, "storage_deletion_verified": None,
    }
    assert trial.metrics.forgetting_accuracy is None
    assert trial.metrics.recall_at_k is None
    assert trial.pre_forgetting_ranking.recall_at_k == 1
    assert trial.primary.synthetic_context_tokens > 0
    assert trial.primary.namespace != trial.pre_forgetting.namespace


def test_controlled_ranking_miss_and_context_exclusion_are_distinct():
    from memory_lab.embeddings import EmbeddingResult

    dataset = read_dataset(FIXTURE)
    case = dataset.scenario("case-001").case
    history = dataset.replay(case.id, 10)
    distractor = history[0].user_message.content
    fact = next(turn for turn in history if turn.id == case.expected.relevant_turn_ids[0])

    class ControlledEmbedding(LexicalEmbedding):
        def embed(self, text):
            if text == case.query.text or text.startswith(distractor):
                vector = (1, 0)
            elif text.startswith(fact.user_message.content):
                vector = (0.6, 0.8)
            else:
                vector = (0, 1)
            return EmbeddingResult(np.array(vector, dtype=np.float32))

    def run(k):
        runner = BenchmarkRunner(
            dataset, REFERENCE_SHA256, "test", RunnerConfig(retrieval_k=k, max_context_turns=1),
            lambda _, limit: VectorMemory(limit, k, ControlledEmbedding(2)), StubModel(),
        )
        return runner.run_trial(case, Strategy.VECTOR_MEMORY, 10, 1)

    missed, excluded = run(1), run(2)
    assert missed.metrics.recall_at_k == 0
    assert missed.retrieval_audit.relevant_retrieved_ids == ()
    assert missed.primary.context_truncated is False
    assert excluded.metrics.recall_at_k == 1
    assert excluded.retrieval_audit.relevant_retrieved_ids == (fact.id,)
    assert excluded.retrieval_audit.relevant_context_ids == ()
    assert excluded.primary.context_truncated is True
    assert excluded.primary.vector_search.excluded_turn_ids == (fact.id,)
    assert missed.metrics.task_accuracy == excluded.metrics.task_accuracy == 0

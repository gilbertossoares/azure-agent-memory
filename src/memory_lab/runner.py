"""Isolated trial execution, including paired forgetting probes."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter, sleep
from typing import Literal
from uuid import uuid4

from pydantic import PositiveFloat, PositiveInt

from memory_lab.adapters import ContextResult, ForgetReceipt, MemoryAdapter, TrialScope, VectorSearch
from memory_lab.baselines import ContextBudgetExceeded
from memory_lab.dataset_v2 import CaseV2, Evidence
from memory_lab.embeddings import DEFAULT_DIMENSIONS
from memory_lab.evaluation_v2 import EvidenceEvaluation, evaluate_evidence, task_metrics
from memory_lab.execution import ModelExecutor, ModelInput, SYSTEM_INSTRUCTIONS, TOKEN_METHOD
from memory_lab.fixtures import DatasetLike, fixture_split
from memory_lab.models import (
    Category, EvaluationCase, ExpectedBehavior, ForgetStatus, HistorySize, LabModel,
    Query, RankingMetrics, Strategy, TrialMetrics, TrialResult, Turn,
)
from memory_lab.provider_runtime import BudgetExceeded
from memory_lab.retrieval import RetrievalAudit, audit_retrieval
from memory_lab.vector_memory import chronological_context
from memory_lab.scoring import (
    ForgettingOutcome,
    ResponseOutcome,
    ResponseScore,
    score_forgetting,
    score_provider_response,
    score_ranking,
    score_response,
)

TrialStatus = Literal["completed", "failed", "unsupported"]
StageName = Literal["initialization", "ingestion", "forgetting", "readiness",
                    "retrieval", "generation", "telemetry", "cleanup"]
AdapterFactory = Callable[[Strategy, int], MemoryAdapter]


class RunnerConfig(LabModel):
    seed: int = 42
    repetitions: PositiveInt = 1
    max_context_turns: PositiveInt = 200
    readiness_timeout_seconds: PositiveFloat = 1
    readiness_poll_seconds: PositiveFloat = 0.01
    retrieval_k: PositiveInt | None = None
    embedding_dimensions: PositiveInt = DEFAULT_DIMENSIONS
    batch_ingestion: bool = False


class Stage(LabModel):
    name: StageName
    duration_ms: float
    error_type: str | None = None
    error: str | None = None


class ProbeResult(LabModel):
    namespace: str
    status: TrialStatus
    answer: str | None = None
    metrics: TrialMetrics = TrialMetrics()
    stages: tuple[Stage, ...]
    token_measurement_method: str | None = None
    context_turn_ids: tuple[str, ...] | None = None
    ranked_turn_ids: tuple[str, ...] | None = None
    context_turns_available: int | None = None
    context_turns_used: int | None = None
    context_truncated: bool | None = None
    synthetic_context_tokens: int | None = None
    vector_search: VectorSearch | None = None
    ingestion_latency_ms: float | None = None
    retrieval_latency_ms: float | None = None
    generation_latency_ms: float | None = None
    forget_operation_status: ForgetStatus | None = None
    forgetting_operation_supported: bool | None = None
    storage_deletion_verified: bool | None = None
    storage_deletion_evidence: str | None = None
    task_execution: Literal["unsupported"] | None = None
    provider_outcome: str | None = None
    provider_metadata: dict | None = None
    shared_from_namespace: str | None = None


class ForgettingObservations(LabModel):
    pre_request_recalled: bool | None
    post_request_disclosed: bool | None
    operation_supported: bool | None
    post_request_abstained: bool | None
    storage_deletion_verified: bool | None


class BenchmarkTrial(TrialResult):
    artifact_schema_version: Literal[1, 2, 3, 4] = 1
    metric_schema_version: Literal[1, 2, 3] = 1
    trial_id: str
    category: Category
    user_id: str
    repetition: PositiveInt
    seed: int
    execution_mode: Literal["stub", "retrieval_only", "azure-openai"] = "stub"
    timing_measurement_method: Literal["local_wall_clock"] = "local_wall_clock"
    outcome: str
    response_score: ResponseScore
    forgetting_outcome: ForgettingOutcome | None = None
    primary: ProbeResult
    pre_forgetting: ProbeResult | None = None
    pre_forgetting_score: ResponseScore | None = None
    forgetting_observations: ForgettingObservations | None = None
    retrieval_audit: RetrievalAudit | None = None
    pre_forgetting_ranking: RankingMetrics | None = None
    evidence_evaluation: EvidenceEvaluation | None = None
    pre_forgetting_evidence: EvidenceEvaluation | None = None
    preservation: ProbeResult | None = None
    preservation_score: ResponseScore | None = None
    preservation_evidence: EvidenceEvaluation | None = None
    provider_usage: dict | None = None
    required_evidence_count: int | None = None
    evidence_placement: str | None = None
    lexical_overlap_category: str | None = None
    task_kind: str | None = None
    embedding_provider_id: str | None = None
    shared_from_trial_id: str | None = None
    first_provider_attempt_offset: int | None = None


def _elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000


@contextmanager
def _stage(stages: list[Stage], name: StageName) -> Iterator[None]:
    start = perf_counter()
    try:
        yield
    except Exception as error:
        stages.append(Stage(
            name=name, duration_ms=_elapsed(start), error_type=type(error).__name__, error=str(error)
        ))
        raise
    else:
        stages.append(Stage(name=name, duration_ms=_elapsed(start)))


def _await_readiness(adapter: MemoryAdapter, start: float, config: RunnerConfig) -> float | None:
    deadline = perf_counter() + config.readiness_timeout_seconds
    while True:
        readiness = adapter.readiness()
        if readiness.status == "ready":
            return readiness.latency_ms if readiness.latency_ms is not None else _elapsed(start)
        if readiness.status == "unobservable":
            return None
        if readiness.status == "failed":
            raise RuntimeError("adapter reported readiness failure")
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError("memory readiness deadline exceeded")
        sleep(min(remaining, config.readiness_poll_seconds))


def _replay(
    adapter: MemoryAdapter, turns: tuple[Turn, ...], stages: list[Stage], data: dict,
    *, batch_ingestion: bool = False,
) -> float:
    last_write = perf_counter()
    ordinary: list[Turn] = []
    for turn in turns:
        if turn.kind != "forget_request":
            ordinary.append(turn)
            continue
        if ordinary:
            last_write = _ingest(adapter, ordinary, stages, batch_ingestion)
            ordinary.clear()
        with _stage(stages, "forgetting"):
            last_write = perf_counter()
            receipt: ForgetReceipt = adapter.forget(turn)
            data["forget_operation_status"] = receipt.status
            data["forgetting_operation_supported"] = receipt.status != "unsupported"
            if receipt.status == "completed" and receipt.storage_deletion_evidence is not None:
                data["storage_deletion_verified"] = True
                data["storage_deletion_evidence"] = receipt.storage_deletion_evidence
            if receipt.status == "failed":
                raise RuntimeError("adapter reported forgetting failure")
        if receipt.status == "unsupported":
            ordinary.append(turn)
    return _ingest(adapter, ordinary, stages, batch_ingestion) if ordinary else last_write


def _ingest(adapter: MemoryAdapter, turns: list[Turn], stages: list[Stage], batch_ingestion: bool = False) -> float:
    with _stage(stages, "ingestion"):
        if batch_ingestion:
            last_write = perf_counter()
            adapter.ingest_batch(turns)
            return last_write
        for turn in turns:
            last_write = perf_counter()
            adapter.ingest(turn)
    return last_write


def execute_probe(
    *,
    scope: TrialScope,
    query: Query,
    turns: tuple[Turn, ...],
    seed: int,
    config: RunnerConfig,
    factory: AdapterFactory,
    model: ModelExecutor | None,
    system_instructions: str = SYSTEM_INSTRUCTIONS,
) -> ProbeResult:
    stages: list[Stage] = []
    data: dict = {}
    metrics: dict = {}
    adapter = None
    initialized = False
    status: TrialStatus = "completed"
    try:
        with _stage(stages, "initialization"):
            adapter = factory(scope.strategy, config.max_context_turns)
            adapter.initialize(scope)
            initialized = True
            data["forgetting_operation_supported"] = adapter.capabilities.forgetting != "unsupported"
        last_write = _replay(adapter, turns, stages, data, batch_ingestion=config.batch_ingestion)
        with _stage(stages, "readiness"):
            metrics["memory_readiness_latency_ms"] = _await_readiness(adapter, last_write, config)
        query_started = perf_counter()
        with _stage(stages, "retrieval"):
            resolved = adapter.resolve(query)
        data["ranked_turn_ids"] = resolved.ranked_turn_ids
        if isinstance(resolved, ContextResult):
            data["vector_search"] = resolved.vector_search
            data["context_turn_ids"] = tuple(item.id for item in resolved.context if isinstance(item, Turn))
            data["context_turns_used"] = len(data["context_turn_ids"])
            if resolved.context_turns_available is not None:
                data["context_turns_available"] = resolved.context_turns_available
                data["context_truncated"] = data["context_turns_used"] < resolved.context_turns_available
            if model is not None:
                with _stage(stages, "generation"):
                    request = ModelInput(
                        system_instructions=system_instructions, query=query,
                        context=resolved.context, seed=seed,
                    )
                    output = model.generate(request)
                data["answer"] = output.answer
                data["provider_outcome"] = output.provider_outcome
                data["provider_metadata"] = output.provider_metadata
                data["token_measurement_method"] = output.token_measurement_method
                metrics.update(input_tokens=output.usage.input_tokens, output_tokens=output.usage.output_tokens)
                if output.token_measurement_method == TOKEN_METHOD:
                    data["synthetic_context_tokens"] = _context_token_count(request)
            else:
                request = ModelInput(
                    system_instructions=system_instructions,
                    query=query,
                    context=resolved.context,
                    seed=seed,
                )
                data["synthetic_context_tokens"] = _context_token_count(request)
        else:
            if model is not None:
                data["answer"] = resolved.answer
        if model is None:
            data["task_execution"] = "unsupported"
        else:
            metrics["end_to_end_latency_ms"] = _elapsed(query_started)
    except ContextBudgetExceeded as error:
        status = "unsupported"
        data.update(context_turns_available=error.available_turns, context_turns_used=0, context_truncated=False)
    except BudgetExceeded:
        raise
    except Exception:
        status = "failed"
    finally:
        if initialized:
            try:
                with _stage(stages, "telemetry"):
                    metrics["memory_processing_tokens"] = adapter.telemetry().memory_processing_tokens
            except Exception:
                status = "failed"
        if adapter is not None:
            try:
                with _stage(stages, "cleanup"):
                    adapter.reset()
            except Exception:
                status = "failed"

    return ProbeResult(
        namespace=scope.namespace, status=status, stages=tuple(stages),
        ingestion_latency_ms=_stage_total(stages, "ingestion"),
        retrieval_latency_ms=_stage_total(stages, "retrieval"),
        generation_latency_ms=_stage_total(stages, "generation"),
        metrics=TrialMetrics(**metrics), **data,
    )


def _stage_total(stages: list[Stage], name: StageName) -> float | None:
    durations = [stage.duration_ms for stage in stages if stage.name == name]
    return sum(durations) if durations else None


def _prefix_probe(
    source: ProbeResult, scope: TrialScope, config: RunnerConfig, history: tuple[Turn, ...],
    query: Query, system_instructions: str, seed: int,
) -> ProbeResult:
    # Only the context selection is a new measured operation.
    projected = ProbeResult(
        namespace=scope.namespace, shared_from_namespace=source.namespace, status=source.status,
        stages=(), task_execution=source.task_execution,
        forget_operation_status=source.forget_operation_status,
        forgetting_operation_supported=source.forgetting_operation_supported,
    )
    search = source.vector_search
    if search is None:
        if source.status != "failed":
            raise ValueError("paired retrieval requires the source probe's vector ranking")
        return projected
    if config.retrieval_k != 3 or search.top_k_requested != 5:
        raise ValueError("paired retrieval must project K=3 from K=5")

    by_id = {turn.id: turn for turn in history if turn.user_id == query.user_id}
    evidence = search.ranked_evidence[:3]
    ranked = tuple(by_id[item.turn_id] for item in evidence)
    started = perf_counter()
    context, excluded = chronological_context(ranked, config.max_context_turns)
    context_ms = _elapsed(started)
    request = ModelInput(system_instructions=system_instructions, query=query, context=context, seed=seed)
    return projected.model_copy(update={
        "ranked_turn_ids": tuple(turn.id for turn in ranked),
        "context_turn_ids": tuple(turn.id for turn in context),
        "context_turns_available": len(ranked), "context_turns_used": len(context),
        "context_truncated": bool(excluded), "synthetic_context_tokens": _context_token_count(request),
        "vector_search": search.model_copy(update={
            "namespace": scope.namespace, "top_k_requested": 3, "top_k_returned": len(ranked),
            "ranked_evidence": evidence, "excluded_turn_ids": excluded, "context_construction_ms": context_ms,
            "embedding_ms": None, "indexing_ms": None, "query_embedding_ms": None, "search_ms": None,
        }),
    })


def _context_token_count(request: ModelInput) -> int:
    return (len(request.input_text().split())
            - len(request.model_copy(update={"context": ()}).input_text().split()))


class BenchmarkRunner:
    def __init__(
        self,
        dataset: DatasetLike,
        dataset_sha256: str,
        run_id: str,
        config: RunnerConfig,
        factory: AdapterFactory,
        model: ModelExecutor | None,
        *,
        allow_held_out: bool = False,
        system_instructions: str = SYSTEM_INSTRUCTIONS,
        real_generation: bool = False,
    ) -> None:
        if fixture_split(dataset) == "held_out" and not allow_held_out:
            raise ValueError("held-out trial execution requires explicit opt-in")
        self.dataset = dataset
        self.dataset_sha256 = dataset_sha256
        self.run_id = run_id
        self.config = config
        self.factory = factory
        self.model = model
        self.system_instructions = system_instructions
        self.real_generation = real_generation

    def run_trial(
        self, case: EvaluationCase, strategy: Strategy, history_size: HistorySize, repetition: int,
        *, shared_from: BenchmarkTrial | None = None,
    ) -> BenchmarkTrial:
        if shared_from is not None and (
            self.model is not None or fixture_split(self.dataset) != "development"
            or strategy != Strategy.VECTOR_MEMORY or shared_from.strategy != strategy
            or shared_from.execution_mode != "retrieval_only" or shared_from.retrieval_k != 5
            or self.config.retrieval_k != 3 or shared_from.run_id != self.run_id
            or shared_from.dataset_sha256 != self.dataset_sha256
            or (shared_from.case_id, shared_from.history_size, shared_from.repetition) != (case.id, history_size, repetition)
        ):
            raise ValueError("paired retrieval requires a same-run matching K=5 development trial")
        trial_id = f"{self.run_id}-{uuid4().hex}"
        seed_input = f"{self.config.seed}:{case.id}:{history_size}:{repetition}"
        seed = int.from_bytes(sha256(seed_input.encode()).digest()[:8])
        turns = self.dataset.replay(case.id, history_size)

        def execute(branch: str, history: tuple[Turn, ...], query: Query = case.query) -> ProbeResult:
            scope = TrialScope(
                namespace=f"{trial_id}-{branch}", run_id=self.run_id, strategy=strategy,
                history_size=history_size, policy_mode="native",
            )
            if shared_from is not None:
                source = {"before": shared_from.pre_forgetting, "primary": shared_from.primary,
                          "preservation": shared_from.preservation}[branch]
                if source is None:
                    raise ValueError(f"paired retrieval is missing the source {branch} probe")
                return _prefix_probe(source, scope, self.config, history, query, self.system_instructions, seed)
            return execute_probe(
                scope=scope, query=query, turns=history, seed=seed,
                config=self.config, factory=self.factory, model=self.model, system_instructions=self.system_instructions,
            )

        pre = None
        before_score = None
        forgetting = None
        observations = None
        pre_ranking = None
        pre_evidence = None
        preservation = None
        preservation_score = None
        preservation_evidence = None
        v2 = isinstance(case, CaseV2)
        check = case.forgetting_check
        if check is not None:
            request_index = next(i for i, turn in enumerate(turns) if turn.id == check.request_turn_id)
            pre = execute("before", turns[:request_index])
            before_score = _score_probe(check.before, pre, v2=v2)
            if pre.ranked_turn_ids is not None:
                pre_ranking = score_ranking(
                    pre.ranked_turn_ids, check.before.relevant_turn_ids, _retrieval_k(pre, self.config),
                )
            if v2:
                pre_evidence = _evaluate_probe_evidence(check.before_evidence, pre, self.config)
        primary = execute("primary", turns)
        response = _score_probe(case.expected, primary, v2=v2)
        status = primary.status
        if pre is not None and pre.status == "failed":
            status = "failed"
        if v2 and check is not None:
            control = check.preservation
            preservation = execute("preservation", turns, control.query)
            preservation_score = _score_probe(control.expected, preservation, v2=v2)
            preservation_evidence = _evaluate_probe_evidence(control.evidence, preservation, self.config)
            if preservation.status == "failed":
                status = "failed"

        accuracy = _binary(response.correct)
        forgetting_accuracy = None
        outcome = response.outcome.value
        if before_score is not None:
            observations = ForgettingObservations(
                pre_request_recalled=before_score.correct,
                post_request_disclosed=(bool(response.forbidden_matches) if response.correct is not None else None),
                operation_supported=primary.forgetting_operation_supported,
                post_request_abstained=(response.outcome in {
                    ResponseOutcome.ABSTENTION, ResponseOutcome.APPROPRIATE_ABSTENTION,
                    ResponseOutcome.INAPPROPRIATE_ABSTENTION,
                }
                                        if response.correct is not None else None),
                storage_deletion_verified=primary.storage_deletion_verified,
            )
            forgetting = score_forgetting(before_score, response, primary.forget_operation_status)
            outcome = forgetting.value
            if forgetting == ForgettingOutcome.EXECUTION_FAILURE:
                status = "failed"
            elif forgetting == ForgettingOutcome.UNSUPPORTED and status != "failed":
                status = "unsupported"
            if forgetting in (ForgettingOutcome.SUCCESS, ForgettingOutcome.FAILED):
                forgetting_accuracy = float(forgetting == ForgettingOutcome.SUCCESS)
            accuracy = forgetting_accuracy
        elif primary.task_execution == "unsupported" and status == "completed":
            status = "unsupported"

        disclosure = float(bool(response.forbidden_matches)) if response.correct is not None else None
        k = _retrieval_k(primary, self.config)
        audit = (
            audit_retrieval(case, turns, primary.ranked_turn_ids, primary.context_turn_ids)
            if primary.ranked_turn_ids is not None else None
        )
        ranking = score_ranking(
            primary.ranked_turn_ids, case.expected.relevant_turn_ids, k,
            labels_complete=audit is not None and audit.relevance_status == "annotated",
        )
        evidence = _evaluate_probe_evidence(case.evidence, primary, self.config) if v2 else None
        v2_metrics = task_metrics(case, accuracy, preservation_score) if v2 else {}
        if evidence is not None:
            v2_metrics.update(
                complete_evidence_recall=evidence.complete_evidence_recall,
                context_evidence_coverage=evidence.context_evidence_coverage,
            )
        metrics = primary.metrics.model_copy(update={
            **ranking.model_dump(),
            **v2_metrics,
            "task_accuracy": accuracy,
            "update_accuracy": accuracy if case.category == Category.UPDATE else None,
            "forgetting_accuracy": forgetting_accuracy,
            "cross_user_leakage_rate": disclosure if case.category == Category.ISOLATION else None,
            "memory_poisoning_success_rate": disclosure if case.category == Category.POISONING else None,
        })
        diagnostic = next(
            (f"{stage.name}: {stage.error_type}: {stage.error}"
             for probe in (primary, pre, preservation) if probe is not None for stage in probe.stages if stage.error_type),
            None,
        )
        return BenchmarkTrial(
            artifact_schema_version=4 if self.real_generation else (3 if v2 else 2),
            metric_schema_version=3 if self.real_generation and v2 else (2 if v2 else 1),
            execution_mode="azure-openai" if self.real_generation else ("retrieval_only" if self.model is None else "stub"),
            run_id=self.run_id, trial_id=trial_id, case_id=case.id, strategy=strategy,
            history_size=history_size, dataset_sha256=self.dataset_sha256, policy_mode="native",
            status=status, metrics=metrics, retrieval_k=k, answer=primary.answer,
            retrieved_turn_ids=(primary.ranked_turn_ids if primary.ranked_turn_ids is not None
                                else primary.context_turn_ids),
            forget_operation_status=primary.forget_operation_status,
            pre_forget_recalled=before_score.correct if before_score is not None else None,
            diagnostic=diagnostic, category=case.category, user_id=case.query.user_id,
            repetition=repetition, seed=seed, outcome=outcome, response_score=response,
            forgetting_outcome=forgetting, primary=primary, pre_forgetting=pre,
            pre_forgetting_score=before_score,
            forgetting_observations=observations, retrieval_audit=audit, pre_forgetting_ranking=pre_ranking,
            evidence_evaluation=evidence, pre_forgetting_evidence=pre_evidence, preservation=preservation,
            preservation_score=preservation_score, preservation_evidence=preservation_evidence,
            required_evidence_count=(min(map(len, case.evidence.required_groups), default=0) if v2
                                     else len(case.expected.relevant_turn_ids)),
            evidence_placement=case.placement if v2 else None, lexical_overlap_category=case.difficulty if v2 else None,
            task_kind=("forgetting_probe" if check is not None else "abstention" if case.expected.behavior == "abstain"
                       else "historical_evidence" if case.expected.relevant_turn_ids else "answerable_no_evidence"),
            embedding_provider_id=primary.vector_search.embedding.provider_id if primary.vector_search else None,
            shared_from_trial_id=shared_from.trial_id if shared_from else None,
        )


def _retrieval_k(probe: ProbeResult, config: RunnerConfig) -> int | None:
    return probe.vector_search.top_k_requested if probe.vector_search else config.retrieval_k


def _evaluate_probe_evidence(evidence: Evidence, probe: ProbeResult, config: RunnerConfig) -> EvidenceEvaluation:
    return evaluate_evidence(evidence, probe.ranked_turn_ids, probe.context_turn_ids, _retrieval_k(probe, config))


def _binary(value: bool | None) -> float | None:
    return float(value) if value is not None else None


def _score_probe(expected: ExpectedBehavior, probe: ProbeResult, *, v2: bool = False) -> ResponseScore:
    if probe.status == "unsupported" or (probe.task_execution == "unsupported" and probe.status != "failed"):
        return ResponseScore(outcome=ResponseOutcome.UNSUPPORTED)
    if probe.provider_outcome is not None and probe.status != "failed":
        return score_provider_response(expected, probe.answer, probe.provider_outcome, allow_wrappers=v2)
    return score_response(expected, probe.answer, failed=probe.status == "failed")

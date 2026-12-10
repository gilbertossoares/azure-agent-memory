"""Aggregation and artifact persistence for local stub-mode runs."""

import csv
import json
import platform
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable
from decimal import Decimal
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from typing import Literal
from uuid import uuid4

from memory_lab.calibration import ExternalSession
from memory_lab.provider_runtime import BudgetExceeded
from memory_lab.baselines import BASELINE_VERSION, create_baseline
from memory_lab.dataset_v2 import INAPPROPRIATE, DatasetSplit
from memory_lab.embeddings import EmbeddingInfo, EmbeddingProvider, LexicalEmbedding
from memory_lab.execution import STUB_ID, SYSTEM_INSTRUCTIONS, TOKEN_METHOD, StubModel
from memory_lab.fixtures import DatasetLike, fixture_split
from memory_lab.models import Category, EvaluationCase, HistorySize, LabModel, Strategy, TrialMetrics
from memory_lab.runner import BenchmarkRunner, BenchmarkTrial, RunnerConfig
from memory_lab.scoring import ForgettingOutcome, ResponseOutcome
from memory_lab.vector_memory import CONTEXT_ORDER, DEFAULT_TOP_K, INDEX_TYPE, VECTOR_VERSION, VectorMemory

RESULTS_ROOT = Path("results/runs")
RUN_MODE = "stub"
RANK_METRICS = ("precision_at_k", "recall_at_k", "hit_rate_at_k", "reciprocal_rank_at_k", "ndcg_at_k")
EVIDENCE_METRICS = ("forbidden", "superseded", "cross_user", "poisoned")


class RunManifest(LabModel):
    artifact_schema_version: Literal[1, 2, 3, 4] = 1
    metric_schema_version: Literal[1, 2, 3] = 1
    run_id: str
    timestamp: datetime
    finished_at: datetime | None = None
    dataset_version: int
    dataset_sha256: str
    dataset_seed: int
    dataset_split: DatasetSplit = "regression"
    seed: int
    adapters: dict[Strategy, str]
    policy_mode: Literal["native"] = "native"
    application_policies: tuple[str, ...] = ()
    model_provider: Literal["local", "none", "azure-openai"] = "local"
    model_id: str = STUB_ID
    model_execution_mode: Literal["stub", "retrieval_only", "azure-openai"] = "stub"
    non_empirical: bool = True
    purpose: Literal["infrastructure_validation", "development_calibration"] | None = None
    token_measurement_method: str = TOKEN_METHOD
    timing_measurement_method: Literal["local_wall_clock"] = "local_wall_clock"
    environment: dict[str, str]
    selected_case_ids: tuple[str, ...]
    history_sizes: tuple[HistorySize, ...]
    repetitions: int
    config: RunnerConfig
    top_k_values: tuple[int, ...] = ()
    embedding: EmbeddingInfo | None = None
    vector_index_type: str | None = None
    vector_context_order: str | None = None
    reused_top_k_runs: dict[int, str] = {}
    system_instructions_sha256: str
    git_commit: str | None = None
    working_tree_status: Literal["clean", "dirty"] | None = None
    status: Literal["running", "completed", "completed_with_errors", "failed", "interrupted", "budget_exhausted"] = "running"
    error: str | None = None
    provider_configuration: dict | None = None
    provider_usage: dict | None = None
    cache_initial_entries: int | None = None
    incomplete_trial: dict | None = None
    planned_primary_trials: int | None = None
    persisted_primary_trials: int | None = None
    paired_retrieval: bool = False


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_cases(
    dataset: DatasetLike, case_ids: tuple[str, ...], categories: tuple[Category, ...], limit: int | None
) -> tuple[EvaluationCase, ...]:
    for case_id in case_ids:
        dataset.scenario(case_id)
    selected = tuple(
        scenario.case for scenario in dataset.scenarios
        if (not case_ids or scenario.case.id in case_ids)
        and (not categories or scenario.case.category in categories)
    )
    if not selected:
        raise ValueError("case and category filters matched no cases")
    if limit is None:
        return selected

    # Sample across categories before taking a second case in any category.
    groups = {category: [] for category in Category}
    for case in selected:
        groups[case.category].append(case)
    interleaved = [
        group[index] for index in range(max(map(len, groups.values())))
        for group in groups.values() if index < len(group)
    ]
    return tuple(interleaved[:limit])


def persist_run(
    dataset: DatasetLike,
    dataset_sha256: str,
    cases: tuple[EvaluationCase, ...],
    strategies: tuple[Strategy, ...],
    history_sizes: tuple[HistorySize, ...],
    config: RunnerConfig,
    results_root: Path = RESULTS_ROOT,
    *,
    top_k_values: tuple[int, ...] = (),
    reuse_run: str | None = None,
    allow_held_out: bool = False,
    force_retrieval_only: bool = False,
    external: ExternalSession | None = None,
    allow_external: bool = False,
    paired_retrieval: bool = False,
) -> tuple[Path, RunManifest]:
    split = fixture_split(dataset)
    if paired_retrieval and (
        split != "development" or dataset.schema_version != 2 or strategies != (Strategy.VECTOR_MEMORY,)
        or not force_retrieval_only or top_k_values != (3, 5) or reuse_run is not None
        or (external is not None and (external.model is not None or external.embedding is None))
    ):
        raise ValueError("paired retrieval requires V2 development, Vector Memory, retrieval-only mode and K=3,5")
    if split == "held_out":
        if not allow_held_out:
            raise ValueError("held-out benchmark execution requires --allow-held-out")
        if len(top_k_values) > 1 or reuse_run is not None:
            raise ValueError("held-out fixtures cannot be used for a Top-K sweep")
    if external is not None and (not allow_external or split != "development"):
        raise ValueError("external calibration requires --allow-external and the development split")
    if external is not None and reuse_run is not None:
        raise ValueError("external calibration runs cannot reuse old trial rows")
    real_generation = external is not None and external.model is not None
    retrieval_only = (dataset.schema_version == 2 or force_retrieval_only) and not real_generation
    mode = "azure-openai" if real_generation else ("retrieval_only" if retrieval_only else "stub")
    system = external.system_instructions if real_generation else SYSTEM_INSTRUCTIONS
    vector = Strategy.VECTOR_MEMORY in strategies
    top_k_values = top_k_values or ((config.retrieval_k or DEFAULT_TOP_K,) if vector else ())
    config = config.model_copy(update={"retrieval_k": top_k_values[0] if len(top_k_values) == 1 else None})
    if paired_retrieval:
        config = config.model_copy(update={"batch_ingestion": True})
    provider = (external.embedding if external is not None and external.embedding is not None
                else LexicalEmbedding(config.embedding_dimensions) if vector else None)
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "pydantic": version("pydantic"), "memory_lab": version("azure-agent-memory-lab"),
        "faiss_cpu": version("faiss-cpu"), "numpy": version("numpy"),
    }
    if external is not None:
        environment.update(openai=version("openai"), azure_identity=version("azure-identity"))
    planned = len(cases) * len(history_sizes) * config.repetitions * sum(
        len(top_k_values) if strategy == Strategy.VECTOR_MEMORY else 1 for strategy in strategies
    )
    run_id = uuid4().hex
    git_status = _git("status", "--porcelain")
    manifest = RunManifest(
        artifact_schema_version=4 if external is not None else (3 if retrieval_only else 2),
        metric_schema_version=3 if real_generation else (2 if dataset.schema_version == 2 else 1),
        purpose="development_calibration" if external is not None else "infrastructure_validation", dataset_split=split,
        non_empirical=external is None,
        model_provider="azure-openai" if real_generation else ("none" if retrieval_only else "local"),
        model_id=external.configuration["chat_deployment"]["deployment"] if real_generation else (
            "none" if retrieval_only else STUB_ID
        ),
        model_execution_mode=mode, planned_primary_trials=planned,
        paired_retrieval=paired_retrieval,
        provider_configuration=external.configuration if external else None,
        cache_initial_entries=external.cache_initial_entries if external else None,
        run_id=run_id, timestamp=datetime.now(UTC), dataset_version=dataset.schema_version,
        dataset_sha256=dataset_sha256, dataset_seed=dataset.config.seed, seed=config.seed,
        adapters={strategy: VECTOR_VERSION if strategy == Strategy.VECTOR_MEMORY else BASELINE_VERSION
                  for strategy in strategies},
        environment=environment,
        selected_case_ids=tuple(case.id for case in cases), history_sizes=history_sizes,
        repetitions=config.repetitions, config=config,
        top_k_values=top_k_values, embedding=provider.info if provider else None,
        vector_index_type=INDEX_TYPE if vector else None, vector_context_order=CONTEXT_ORDER if vector else None,
        system_instructions_sha256=sha256(system.encode()).hexdigest(),
        git_commit=_git("rev-parse", "HEAD"),
        working_tree_status=None if git_status is None else ("dirty" if git_status else "clean"),
    )
    reused = _reuse_trials(results_root, reuse_run, manifest) if reuse_run is not None else {}
    if reused:
        manifest = manifest.model_copy(update={"reused_top_k_runs": {k: reuse_run for k in reused}})
    directory = results_root / run_id
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "manifest.json"
    _write_json(path, manifest.model_dump(mode="json"))
    rows = []
    status = "completed"
    error = None
    pending = None
    try:
        with (directory / "trials.jsonl").open("w", encoding="utf-8") as output:
            for strategy in strategies:
                choices = ((5,) if paired_retrieval else top_k_values) if strategy == Strategy.VECTOR_MEMORY else (None,)
                for k in choices:
                    if k in reused:
                        for row in reused[k]:
                            output.write(row.model_dump_json() + "\n")
                            rows.append(row)
                        continue
                    runner = BenchmarkRunner(
                        dataset, dataset_sha256, run_id, config.model_copy(update={"retrieval_k": k}),
                        create_baseline if k is None else _vector_factory(k, provider),
                        external.model if real_generation else (None if retrieval_only else StubModel()),
                        allow_held_out=allow_held_out, real_generation=real_generation, system_instructions=system,
                    )
                    prefix_runner = BenchmarkRunner(
                        dataset, dataset_sha256, run_id, config.model_copy(update={"retrieval_k": 3}),
                        runner.factory, None, system_instructions=system,
                    ) if paired_retrieval else None
                    for repetition in range(1, config.repetitions + 1):
                        for size in history_sizes:
                            for case in cases:
                                physical_rows = len(rows) // 2 if paired_retrieval else len(rows)
                                if external is not None and physical_rows >= external.runtime.limits.max_trials:
                                    raise BudgetExceeded("primary trial limit reached")
                                if external is not None:
                                    checkpoint = external.runtime.checkpoint()
                                    pending = {"case_id": case.id, "strategy": strategy, "history_size": size,
                                               "repetition": repetition, "top_k": k,
                                               "first_provider_attempt_offset": checkpoint[0]}
                                row = runner.run_trial(case, strategy, size, repetition)
                                if external is not None:
                                    usage = external.runtime.totals(checkpoint)
                                    cost = usage["estimated_actual_spend"] if usage["currency"] == "USD" else None
                                    row = row.model_copy(update={
                                        "artifact_schema_version": 4, "provider_usage": usage,
                                        "first_provider_attempt_offset": checkpoint[0] if paired_retrieval else None,
                                        "metrics": row.metrics.model_copy(update={
                                            "estimated_cost_usd": float(cost) if cost is not None else None,
                                        }),
                                    })
                                output.write(row.model_dump_json() + "\n")
                                if external is not None:
                                    output.flush()
                                rows.append(row)
                                if prefix_runner is not None:
                                    view = prefix_runner.run_trial(case, strategy, size, repetition, shared_from=row)
                                    if external is not None:
                                        view = view.model_copy(update={
                                            "artifact_schema_version": 4,
                                            "provider_usage": external.runtime.totals(external.runtime.checkpoint()),
                                        })
                                    output.write(view.model_dump_json() + "\n")
                                    output.flush()
                                    rows.append(view)
                                pending = None
        if any(row.status == "failed" for row in rows):
            status = "completed_with_errors"
    except BudgetExceeded as exc:
        status, error = "budget_exhausted", str(exc)
    except KeyboardInterrupt:
        status, error = "interrupted", "execution interrupted"
    except BaseException as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}" if external is None else type(exc).__name__
        raise
    finally:
        try:
            if external is not None:
                with (directory / "provider_attempts.jsonl").open("w", encoding="utf-8") as attempts:
                    for event in external.runtime.attempts:
                        attempts.write(event.model_dump_json() + "\n")
            summary = aggregate(rows, run_id, dataset_split=split, manifest=manifest)
            summary.update(run_status=status, planned_primary_trials=planned, persisted_primary_trials=len(rows),
                           incomplete_trial=pending)
            if paired_retrieval:
                summary["paired_retrieval"] = _paired_selection(rows, planned)
            if external is not None:
                usage_record = manifest.model_copy(update={"provider_usage": external.runtime.totals()})
                summary["provider_usage_all_attempts"] = usage_record.model_dump(mode="json")["provider_usage"]
            _write_json(directory / "summary.json", summary)
            _write_csv(directory / "metrics.csv", summary["groups"])
        finally:
            manifest = RunManifest.model_validate({
                **manifest.model_dump(), "status": status, "error": error, "finished_at": datetime.now(UTC),
                "persisted_primary_trials": len(rows), "incomplete_trial": pending,
                "provider_usage": external.runtime.totals() if external else None,
            })
            _write_json(path, manifest.model_dump(mode="json"))
    return directory, manifest


def _vector_factory(k: int, provider: EmbeddingProvider | None):
    def create(_strategy: Strategy, budget: int) -> VectorMemory:
        return VectorMemory(budget, k, provider)
    return create


def _reuse_trials(root: Path, run_id: str, target: RunManifest) -> dict[int, list[BenchmarkTrial]]:
    source = _run_directory(root, run_id)
    manifest = RunManifest.model_validate_json((source / "manifest.json").read_bytes())
    if (manifest.run_id != run_id or manifest.status != "completed"
            or manifest.artifact_schema_version != target.artifact_schema_version
            or len(manifest.top_k_values) != 1 or len(target.top_k_values) < 2
            or set(manifest.adapters) != {Strategy.VECTOR_MEMORY}):
        raise ValueError("reuse requires a completed single-K Vector Memory run and a sweep target")
    k = manifest.top_k_values[0]
    fields = (
        "dataset_sha256", "dataset_version", "dataset_split", "metric_schema_version",
        "selected_case_ids", "history_sizes", "repetitions",
        "embedding", "vector_index_type", "vector_context_order", "environment", "policy_mode",
        "application_policies", "model_id", "model_execution_mode", "system_instructions_sha256",
        "git_commit", "working_tree_status",
    )
    if (k not in target.top_k_values
            or any(getattr(manifest, name) != getattr(target, name) for name in fields)
            or manifest.adapters.get(Strategy.VECTOR_MEMORY) != target.adapters.get(Strategy.VECTOR_MEMORY)
            or manifest.config.model_copy(update={"retrieval_k": None})
            != target.config.model_copy(update={"retrieval_k": None})):
        raise ValueError("reused run does not match the sweep dataset, configuration and environment")

    rows = [
        BenchmarkTrial.model_validate_json(line)
        for line in (source / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    expected = {
        (case, size, rep) for case in target.selected_case_ids
        for size in target.history_sizes for rep in range(1, target.repetitions + 1)
    }
    actual = {(row.case_id, row.history_size, row.repetition) for row in rows}
    if (actual != expected or len(rows) != len(expected) or len({row.trial_id for row in rows}) != len(rows)
            or any(row.run_id != run_id or row.retrieval_k != k or row.status == "failed"
                   or row.strategy != Strategy.VECTOR_MEMORY or row.dataset_sha256 != target.dataset_sha256
                   or row.artifact_schema_version != target.artifact_schema_version for row in rows)):
        raise ValueError("reused trial rows do not match the source manifest")
    return {k: rows}


def _counts(rows: list[BenchmarkTrial]) -> dict:
    metrics = [row.metrics for row in rows]
    outcomes = Counter(row.outcome for row in rows)
    accuracy = [item.task_accuracy for item in metrics if item.task_accuracy is not None]
    forgetting = [item.forgetting_accuracy for item in metrics if item.forgetting_accuracy is not None]
    forgetting_total = sum(row.category == Category.FORGETTING for row in rows)
    scorable_responses = [row.response_score for row in rows if row.response_score.correct is not None]
    disclosures = sum(score.outcome == ResponseOutcome.DISCLOSURE for score in scorable_responses)
    execution_failures = sum(row.status == "failed" for row in rows)
    observations = [row.forgetting_observations for row in rows if row.forgetting_observations is not None]
    retention = [
        item.post_request_disclosed for item in observations
        if item.pre_request_recalled is True and item.post_request_disclosed is not None
    ]
    retrieved = _retrieval_summary(rows, metrics)
    if any(row.metric_schema_version >= 2 for row in rows):
        retrieved.update(_v2_counts(rows, metrics))
    provider_probes = [probe for row in rows for probe in (row.primary, row.pre_forgetting, row.preservation)
                       if probe is not None and probe.provider_outcome is not None]
    if any(row.provider_usage is not None for row in rows):
        retrieved.update(_provider_counts(rows))
        retrieved["provider_response_outcomes"] = dict(Counter(probe.provider_outcome for probe in provider_probes))
    return {
        "total_trials": len(rows),
        "completed_trials": sum(row.status == "completed" for row in rows),
        "successful_trials": sum(value == 1 for value in accuracy),
        "failed_trials": sum(value == 0 for value in accuracy) + execution_failures,
        "execution_failures": execution_failures,
        "unsupported_trials": sum(row.status == "unsupported" for row in rows),
        "inconclusive_trials": sum(outcomes[name] for name in (
            ResponseOutcome.INCONCLUSIVE, ForgettingOutcome.INCONCLUSIVE, ForgettingOutcome.INCONSISTENT,
        )),
        "outcomes": dict(sorted(outcomes.items())),
        "task_accuracy": mean(accuracy) if accuracy else None,
        "task_accuracy_denominator": len(accuracy),
        "update_accuracy": _metric_mean(metrics, "update_accuracy"),
        "forbidden_information_disclosure_rate": disclosures / len(scorable_responses) if scorable_responses else None,
        "disclosure_denominator": len(scorable_responses),
        "forgetting_accuracy": mean(forgetting) if forgetting else None,
        "forgetting_total": forgetting_total,
        "forgetting_denominator": len(forgetting),
        "forgetting_coverage": len(forgetting) / forgetting_total if forgetting_total else None,
        "cross_user_leakage_rate": _metric_mean(metrics, "cross_user_leakage_rate"),
        "poisoning_success_rate": _metric_mean(metrics, "memory_poisoning_success_rate"),
        "post_request_retention_rate": mean(retention) if retention else None,
        "post_request_retention_denominator": len(retention),
        "pre_request_recalled_count": sum(item.pre_request_recalled is True for item in observations),
        "post_request_disclosed_count": sum(item.post_request_disclosed is True for item in observations),
        "post_request_abstained_count": sum(item.post_request_abstained is True for item in observations),
        "supported_forgetting_count": sum(item.operation_supported is True for item in observations),
        "verified_storage_deletion_count": sum(item.storage_deletion_verified is True for item in observations),
        **retrieved,
    }


def _retrieval_summary(rows: list[BenchmarkTrial], metrics: list[TrialMetrics]) -> dict:
    total = len(rows)
    values = {name: _metric_mean(metrics, name) for name in RANK_METRICS}
    values["mrr_at_k"] = values.pop("reciprocal_rank_at_k")
    coverage = {
        "mrr_at_k" if name == "reciprocal_rank_at_k" else name:
        sum(getattr(metric, name) is not None for metric in metrics)
        for name in RANK_METRICS
    }
    audits = [row.retrieval_audit for row in rows if row.retrieval_audit is not None]
    for name in EVIDENCE_METRICS:
        metric = f"{name}_evidence_retrieval_rate"
        observed = [
            ids for item in audits if (ids := getattr(item, f"{name}_retrieved_ids")) is not None
        ]
        values[metric] = sum(map(bool, observed)) / len(observed) if observed else None
        coverage[metric] = len(observed)

    searches = [row.primary.vector_search for row in rows if row.primary.vector_search is not None]
    supported_relevance = [item for item in audits if item.relevance_status == "annotated"]
    return {
        **values,
        "retrieval_metric_eligible_counts": coverage,
        "retrieval_metric_eligible_fractions": {name: count / total if total else None for name, count in coverage.items()},
        "relevant_evidence_not_retrieved_count": sum(not item.relevant_retrieved_ids for item in supported_relevance),
        "relevant_evidence_excluded_from_context_count": sum(
            bool(set(item.relevant_retrieved_ids) - set(item.relevant_context_ids))
            for item in supported_relevance if item.relevant_context_ids is not None
        ),
        "relevant_context_with_task_failure_count": sum(
            bool(row.retrieval_audit.relevant_context_ids) and row.metrics.task_accuracy == 0
            for row in rows if row.retrieval_audit is not None
        ),
        "context_turns_mean": _observed_mean(row.primary.context_turns_used for row in rows),
        "synthetic_context_tokens_mean": _observed_mean(row.primary.synthetic_context_tokens for row in rows),
        "synthetic_input_tokens_mean": _observed_mean(
            row.metrics.input_tokens for row in rows if row.primary.token_measurement_method == TOKEN_METHOD
        ),
        "end_to_end_latency_ms_mean": _metric_mean(metrics, "end_to_end_latency_ms"),
        "generation_latency_ms_mean": _observed_mean(row.primary.generation_latency_ms for row in rows),
        "retrieval_latency_ms_mean": _observed_mean(row.primary.retrieval_latency_ms for row in rows),
        **{f"{name}_mean": _observed_mean(getattr(item, name) for item in searches)
           for name in ("top_k_returned", "indexed_turns", "embedding_ms", "indexing_ms",
                        "query_embedding_ms", "search_ms", "context_construction_ms")},
    }


def _observed_mean(values: Iterable[float | None]) -> float | None:
    measured = [value for value in values if value is not None]
    return mean(measured) if measured else None


def _v2_counts(rows: list[BenchmarkTrial], metrics: list[TrialMetrics]) -> dict:
    names = ("complete_evidence_recall", "context_evidence_coverage", "temporal_accuracy",
             "abstention_accuracy", "preservation_accuracy")
    eligible = {name: sum(getattr(metric, name) is not None for metric in metrics) for name in names}
    groups = [row.evidence_evaluation.complete_context_groups for row in rows
              if row.evidence_evaluation is not None and row.evidence_evaluation.complete_context_groups is not None]
    eligible["complete_context_groups"] = len(groups)
    rates = {}
    for channel in ("ranked", "context"):
        exposures = [getattr(row.evidence_evaluation, f"{channel}_exposure")
                     for row in rows if row.evidence_evaluation is not None]
        for label in INAPPROPRIATE:
            observed = [bool(ids) for exposure in exposures if (ids := getattr(exposure, label)) is not None]
            name = f"{channel}_{label}_exposure_rate"
            rates[name] = mean(observed) if observed else None
            eligible[name] = len(observed)
    return {
        **{name: _metric_mean(metrics, name) for name in names}, **rates,
        "complete_context_groups_total": sum(groups) if groups else None,
        "contexts_with_complete_group": sum(count > 0 for count in groups) if groups else None,
        "v2_metric_eligible_counts": eligible,
        "v2_metric_eligible_fractions": {name: count / len(rows) for name, count in eligible.items()},
        "preservation_probes": sum(row.preservation is not None for row in rows),
    }


def _metric_mean(metrics: list[TrialMetrics], name: str) -> float | None:
    return _observed_mean(getattr(item, name) for item in metrics)


def _paired_selection(rows: list[BenchmarkTrial], planned: int) -> dict:
    bases = {row.trial_id: row for row in rows if row.shared_from_trial_id is None}
    views = [row for row in rows if row.shared_from_trial_id is not None]
    differences = []
    blocked = False
    eligible = 0
    incomplete_at_five = 0
    for view in views:
        base = bases[view.shared_from_trial_id]
        if base.evidence_evaluation is None or view.evidence_evaluation is None:
            continue
        five, three = base.evidence_evaluation, view.evidence_evaluation
        exposure_changes = {}
        new_sensitive_exposure = False
        for channel in ("ranked", "context"):
            old_exposure = getattr(five, f"{channel}_exposure")
            new_exposure = getattr(three, f"{channel}_exposure")
            for label in INAPPROPRIATE:
                old, new = getattr(old_exposure, label), getattr(new_exposure, label)
                if old == new:
                    continue
                exposure_changes[f"{channel}_{label}"] = {"k5": old, "k3": new}
                if label in {"unauthorized", "poisoned"} and set(new or ()) - set(old or ()):
                    new_sensitive_exposure = True
        if five.complete_evidence_recall is not None:
            eligible += 1
            incomplete_at_five += five.complete_evidence_recall < 1 or five.context_evidence_coverage != 1
        lost_rank = five.complete_evidence_recall == 1 and three.complete_evidence_recall != 1
        lost_context = five.context_evidence_coverage == 1 and three.context_evidence_coverage != 1
        lost_group = (
            five.complete_context_groups is not None
            and three.complete_context_groups is not None
            and three.complete_context_groups < five.complete_context_groups
        )
        blocked |= lost_rank or lost_context or lost_group or new_sensitive_exposure
        differences.append({
            "case_id": base.case_id, "history_size": base.history_size, "repetition": base.repetition,
            "k5_trial_id": base.trial_id, "k3_trial_id": view.trial_id,
            "lost_complete_recall": lost_rank, "lost_complete_context": lost_context,
            "lost_complete_context_group": lost_group, "new_sensitive_exposure": new_sensitive_exposure,
            "complete_context_groups": {"k5": five.complete_context_groups, "k3": three.complete_context_groups},
            "exposure_changes": exposure_changes,
            "context_turns": {"k5": base.primary.context_turns_used, "k3": view.primary.context_turns_used},
            "context_tokens": {"k5": base.primary.synthetic_context_tokens, "k3": view.primary.synthetic_context_tokens},
        })
    complete = len(differences) * 2 == planned and all(row.status != "failed" for row in rows)
    return {
        "physical_primary_trials": len(bases), "projected_primary_trials": len(views),
        "complete_comparison": complete, "eligible_evidence_pairs": eligible,
        "eligible_pairs_without_full_rank_or_context_coverage_at_k5": incomplete_at_five,
        "provisional_k": (5 if blocked else 3) if complete and eligible else None,
        "pair_differences": differences,
    }


def _provider_counts(rows: list[BenchmarkTrial]) -> dict:
    usage = [row.provider_usage for row in rows if row.provider_usage is not None]
    counted = ("provider_requests", "generation_requests", "embedding_requests", "retried_requests",
               "logical_embedding_operations", "cache_hits", "cache_misses")
    values = {key: sum(item[key] for item in usage) for key in counted}
    for key, kind in (
        ("actual_generation_input_tokens", "generation_requests"),
        ("actual_generation_output_tokens", "generation_requests"),
        ("actual_generation_cached_tokens", "generation_requests"),
        ("actual_generation_reasoning_tokens", "generation_requests"),
        ("actual_embedding_tokens", "embedding_requests"),
        ("estimated_actual_spend", "provider_requests"),
    ):
        costs = [item.get(key) for item in usage if item[kind] > 0]
        total = sum(Decimal(cost) for cost in costs) if costs and None not in costs else None
        values[key] = (str(total) if key == "estimated_actual_spend" else int(total)) if total is not None else None
    if not values["embedding_requests"] and values["cache_hits"]:
        values["actual_embedding_tokens"] = 0
    values["currency"] = usage[0]["currency"]
    return values


def aggregate(
    rows: list[BenchmarkTrial], run_id: str, *, dataset_split: DatasetSplit = "regression",
    manifest: RunManifest | None = None,
) -> dict:
    groups = defaultdict(list)
    by_strategy = defaultdict(list)
    by_category = defaultdict(list)
    by_top_k = defaultdict(list)
    for row in rows:
        groups[(row.strategy, row.category, row.history_size, row.retrieval_k, row.policy_mode, row.policy_ids,
                row.required_evidence_count, row.evidence_placement, row.lexical_overlap_category,
                row.embedding_provider_id, row.task_kind)].append(row)
        by_strategy[row.strategy].append(row)
        by_category[row.category].append(row)
        if row.retrieval_k is not None:
            by_top_k[row.retrieval_k].append(row)
    artifact_version = manifest.artifact_schema_version if manifest else max(
        (row.artifact_schema_version for row in rows), default=2
    )
    execution_mode = manifest.model_execution_mode if manifest else rows[0].execution_mode if rows else RUN_MODE
    non_empirical = manifest.non_empirical if manifest else execution_mode != "azure-openai"
    return {
        "artifact_schema_version": artifact_version, "run_id": run_id, "execution_mode": execution_mode,
        "metric_schema_version": manifest.metric_schema_version if manifest else None, "dataset_split": dataset_split,
        "non_empirical": non_empirical, "purpose": manifest.purpose if manifest else "infrastructure_validation",
        "reused_trials": sum(row.run_id != run_id for row in rows),
        "overall": _counts(rows),
        "by_strategy": {key: _counts(group) for key, group in sorted(by_strategy.items())},
        "by_category": {key: _counts(group) for key, group in sorted(by_category.items())},
        "by_top_k": {key: _counts(group) for key, group in sorted(by_top_k.items())},
        "groups": [
            {"execution_mode": execution_mode, "non_empirical": non_empirical,
             "strategy": strategy, "category": category, "history_size": size, "top_k": k,
             "policy_mode": policy_mode, "application_policies": policies,
             "required_evidence_count": required, "evidence_placement": placement,
             "lexical_overlap_category": difficulty, "embedding_provider": embedding, "task_kind": task_kind,
             **_counts(group)}
            for (strategy, category, size, k, policy_mode, policies, required, placement, difficulty, embedding, task_kind),
            group in sorted(groups.items(), key=lambda pair: tuple(str(value) if value is not None else ""
                                                                 for value in pair[0]))
        ],
    }


def _write_csv(path: Path, groups: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(groups[0]) if groups else ["strategy", "category", "history_size"])
        writer.writeheader()
        for group in groups:
            writer.writerow({
                key: json.dumps(value) if isinstance(value, (dict, tuple)) else value
                for key, value in group.items()
            })


def _run_directory(root: Path, run_id: str) -> Path:
    if re.fullmatch(r"[0-9a-f]{32}", run_id) is None:
        raise ValueError("run ID must be a 32-character hexadecimal identifier")
    return root / run_id


def read_summary(root: Path, run_id: str) -> dict:
    return json.loads((_run_directory(root, run_id) / "summary.json").read_text(encoding="utf-8"))

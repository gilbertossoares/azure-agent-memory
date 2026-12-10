"""Offline planning, provider checks, and reviewed configuration records."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from math import ceil
from typing import Literal
import json

from memory_lab.azure_providers import (
    AZURE_SYSTEM_INSTRUCTIONS, AzureDeployment, AzureEmbedding, AzureGeneration, EmbeddingCache,
    GenerationConfig, chat_input_estimate, chat_messages, create_client,
)
from memory_lab.baselines import BASELINE_VERSION
from memory_lab.dataset_v2 import CaseV2
from memory_lab.embeddings import EmbeddingProvider
from memory_lab.execution import SYSTEM_INSTRUCTIONS, ModelExecutor, ModelInput
from memory_lab.fixtures import CHECKSUM_FILE, DatasetLike, fixture_split
from memory_lab.models import EvaluationCase, Strategy
from memory_lab.provider_runtime import BudgetExceeded, ExecutionLimits, Pricing, ProviderFailure, ProviderRuntime
from memory_lab.vector_memory import CONTEXT_ORDER, INDEX_TYPE, VECTOR_VERSION, turn_embedding_text


@dataclass(frozen=True)
class ExternalOptions:
    generation: GenerationConfig
    limits: ExecutionLimits
    dimensions: int
    embedding_batch_size: int = 32
    cache_path: Path | None = None
    pricing: Pricing | None = None
    chat_deployment: AzureDeployment | None = None
    embedding_deployment: AzureDeployment | None = None
    system_instructions: str = AZURE_SYSTEM_INSTRUCTIONS


@dataclass(frozen=True)
class ExternalSession:
    runtime: ProviderRuntime
    model: ModelExecutor | None
    embedding: EmbeddingProvider | None
    configuration: dict
    cache_initial_entries: int | None
    system_instructions: str


@contextmanager
def external_session(options: ExternalOptions, configuration: dict, *, authorized: bool):
    if not authorized:
        raise ValueError("external requests require --allow-external")
    runtime = ProviderRuntime(options.limits, options.pricing)
    model, embedding, cache = None, None, None
    with ExitStack() as stack:
        if options.chat_deployment is not None:
            client = _new_client(options.chat_deployment, options.limits.timeout_seconds)
            stack.callback(client.close)
            model = AzureGeneration(options.chat_deployment, options.generation, runtime, client)
        if options.embedding_deployment is not None:
            if options.cache_path is not None:
                if not options.embedding_deployment.model_version:
                    raise ValueError("embedding caching requires AZURE_OPENAI_EMBEDDING_MODEL_VERSION")
                cache = EmbeddingCache(options.cache_path)
                stack.callback(cache.close)
            client = _new_client(options.embedding_deployment, options.limits.timeout_seconds)
            stack.callback(client.close)
            embedding = AzureEmbedding(
                options.embedding_deployment, options.dimensions, options.embedding_batch_size, runtime, client, cache,
            )
        yield ExternalSession(
            runtime, model, embedding, configuration, cache.initial_entries if cache else None, options.system_instructions,
        )


def _new_client(deployment: AzureDeployment, timeout: float):
    try:
        return create_client(deployment, timeout)
    except Exception:
        raise ValueError("Azure provider SDK initialization failed") from None


def plan_run(
    dataset: DatasetLike, digest: str, cases: tuple[EvaluationCase, ...],
    strategies: tuple[Strategy, ...], sizes: tuple[int, ...], top_k_values: tuple[int, ...],
    *, repetitions: int, seed: int, context_budget: int, model: str, embeddings: str, options: ExternalOptions,
    paired_retrieval: bool = False,
) -> dict:
    chat_count = embed_count = chat_bytes = embed_bytes = 0
    logical_embeddings = batch_ingestions = query_embeddings = 0
    before_count = preservation_count = primary_count = 0
    system = options.system_instructions if model == "azure-openai" else SYSTEM_INSTRUCTIONS
    vector = Strategy.VECTOR_MEMORY in strategies
    for strategy in strategies:
        cutoffs = ((5,) if paired_retrieval else top_k_values) if strategy == Strategy.VECTOR_MEMORY else (None,)
        for cutoff in cutoffs:
            for size in sizes:
                for case in cases:
                    history = dataset.replay(case.id, size)
                    probes = [(case.query, history)]
                    primary_count += 1
                    check = case.forgetting_check
                    if check is not None:
                        request_position = next(i for i, turn in enumerate(history) if turn.id == check.request_turn_id)
                        probes.append((case.query, history[:request_position]))
                        before_count += 1
                        if isinstance(case, CaseV2):
                            probes.append((check.preservation.query, history))
                            preservation_count += 1
                    for query, turns in probes:
                        if strategy == Strategy.VECTOR_MEMORY and embeddings == "azure-openai":
                            logical_embeddings += len(turns) + 1
                            query_embeddings += 1
                            ingestion_requests = len(turns)
                            if paired_retrieval:
                                # The native unsupported-forget operation flushes prior turns first.
                                starts = (0, *(i for i, turn in enumerate(turns) if turn.kind == "forget_request"))
                                ingestion_requests = sum(
                                    ceil((end - start) / options.embedding_batch_size)
                                    for start, end in zip(starts, (*starts[1:], len(turns)), strict=True)
                                )
                            batch_ingestions += ingestion_requests
                            embed_count += ingestion_requests + 1
                            embed_bytes += len(query.text.encode()) + sum(
                                len(turn_embedding_text(turn).encode()) for turn in turns
                            )
                        if model != "azure-openai":
                            continue
                        owned = tuple(turn for turn in turns if turn.user_id == query.user_id)
                        if strategy == Strategy.NO_MEMORY:
                            context = ()
                        elif strategy == Strategy.FULL_HISTORY:
                            if len(owned) > context_budget:
                                continue
                            context = owned
                        else:
                            # Estimate the largest possible selected context without embedding any text.
                            context = tuple(sorted(
                                owned, key=lambda turn: len(turn.user_message.content.encode()) +
                                len(turn.assistant_message.content.encode()), reverse=True,
                            )[:min(cutoff, context_budget)])
                        request = ModelInput(system_instructions=system, query=query, context=context, seed=seed)
                        chat_count += 1
                        chat_bytes += chat_input_estimate(chat_messages(request))

    external_calls = (chat_count + embed_count) * repetitions
    no_retry_cost = None
    if options.pricing is not None and external_calls:
        components = []
        if chat_count and options.chat_deployment:
            components.append(options.pricing.reservation(
                "generation", options.chat_deployment.deployment, chat_bytes,
                chat_count * options.generation.max_output_tokens,
            ))
        if embed_count and options.embedding_deployment:
            components.append(options.pricing.reservation(
                "embedding", options.embedding_deployment.deployment, embed_bytes, 0,
            ))
        if len(components) == bool(chat_count) + bool(embed_count) and all(cost is not None for cost in components):
            no_retry_cost = str(sum(components) * repetitions)
    plan = {
        "dataset_split": fixture_split(dataset), "dataset_sha256": digest,
        "case_ids": [case.id for case in cases], "case_count": len(cases), "history_sizes": sizes,
        "history_variant_count": len(sizes), "adapters": strategies, "adapter_count": len(strategies),
        "repetitions": repetitions, "top_k_values": top_k_values,
        "primary_trials": primary_count * repetitions, "before_forgetting_probes": before_count * repetitions,
        "preservation_probes": preservation_count * repetitions,
        "generation_requests_before_retries": chat_count * repetitions,
        "embedding_requests_cold_before_retries": embed_count * repetitions,
        "total_provider_requests_cold_before_retries": external_calls,
        "input_volume_utf8_plus_chat_framing_estimate": {
            "generation": chat_bytes * repetitions, "embedding": embed_bytes * repetitions,
        },
        "generation_output_token_allowance_before_retries": chat_count * repetitions * options.generation.max_output_tokens,
        "estimated_cold_cost_before_retries": no_retry_cost,
        "currency": options.pricing.currency if options.pricing else None,
        "execution_limits": options.limits.model_dump(mode="json"),
        "note": ("Counts assume full completion and one vector per turn/query, with a cold cache and no retries. "
                 "Input volume and optional prices are estimates, not billing guarantees."),
    }
    if paired_retrieval:
        plan.update(
            paired_retrieval=True,
            primary_trials=2 * primary_count * repetitions,
            physical_primary_trials=primary_count * repetitions,
            shared_primary_trials=primary_count * repetitions,
            shared_before_forgetting_probes=before_count * repetitions,
            shared_preservation_probes=preservation_count * repetitions,
            logical_embedding_operations=logical_embeddings * repetitions,
            cold_ingestion_requests=batch_ingestions * repetitions,
            cold_query_requests=query_embeddings * repetitions,
            cold_requests_without_batching=logical_embeddings * repetitions,
        )
    return plan


def configuration_record(
    plan: dict, *, model: str, embeddings: str, context_budget: int, seed: int, options: ExternalOptions,
) -> dict:
    ledger = json.loads(CHECKSUM_FILE.read_text()) if CHECKSUM_FILE.exists() else {}
    lock = Path("uv.lock")
    system = options.system_instructions if model == "azure-openai" else SYSTEM_INSTRUCTIONS
    vector = Strategy.VECTOR_MEMORY in plan["adapters"]
    configuration = {
        "fixture_checksums": ledger, "dataset_split": plan["dataset_split"], "development_dataset_sha256": plan["dataset_sha256"],
        "generation_provider": model, "embedding_provider": embeddings if vector else None,
        "generation": options.generation.model_dump(mode="json") if model == "azure-openai" else None,
        "chat_deployment": options.chat_deployment.manifest() if options.chat_deployment else None,
        "embedding_deployment": options.embedding_deployment.manifest() if options.embedding_deployment else None,
        "embedding_dimensions": options.dimensions if vector else None,
        "embedding_batch_size": options.embedding_batch_size if embeddings == "azure-openai" else None,
        "normalization": "l2" if vector else None,
        "system_instructions_sha256": sha256(system.encode()).hexdigest(),
        "top_k_values": list(plan["top_k_values"]), "context_budget_turns": context_budget,
        "context_order": CONTEXT_ORDER if vector else None, "vector_index_type": INDEX_TYPE if vector else None,
        "metric_schema_version": 3 if model == "azure-openai" else (1 if plan["dataset_split"] == "regression" else 2),
        "adapter_versions": {strategy: VECTOR_VERSION if strategy == Strategy.VECTOR_MEMORY else BASELINE_VERSION
                             for strategy in plan["adapters"]},
        "policy_mode": "native", "application_policies": [],
        "lockfile_sha256": sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "sdk_versions": {"openai": version("openai"), "azure_identity": version("azure-identity")},
        "cache_policy": "exact_disk" if options.cache_path is not None else "disabled",
        "execution_limits": options.limits.model_dump(mode="json"),
        "pricing": options.pricing.model_dump(mode="json") if options.pricing is not None else None,
        "seed": seed,
    }
    if plan.get("paired_retrieval"):
        configuration.update(paired_retrieval=True, ingestion_mode="batch_between_memory_operations")
    return configuration


def _envelope(
    state: Literal["candidate", "frozen"], config: dict, development_run_id: str | None = None,
    development_observations: dict | None = None,
) -> dict:
    body = {"schema_version": 1, "state": state, "configuration": config, "development_run_id": development_run_id}
    if development_observations is not None:
        body["development_observations"] = development_observations
    digest = sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return {**body, "sha256": digest}


def verify_configuration(path: Path) -> dict:
    record = json.loads(path.read_text())
    if not isinstance(record, dict) or record.get("state") not in {"candidate", "frozen"}:
        raise ValueError("invalid configuration envelope")
    if not isinstance(record.get("configuration"), dict):
        raise ValueError("configuration envelope lacks configuration")
    if record != _envelope(record["state"], record["configuration"], record.get("development_run_id"),
                           record.get("development_observations")):
        raise ValueError("configuration digest mismatch")
    return record


def write_configuration(
    output: Path, config: dict, *, development_manifest: dict | None = None, development_summary: dict | None = None,
) -> dict:
    if development_manifest is None:
        record = _envelope("candidate", config)
    else:
        m = development_manifest
        fixtures = config.get("fixture_checksums") or {}
        if (m.get("status") != "completed" or m.get("non_empirical") is not False
                or m.get("dataset_split") != "development" or not config.get("lockfile_sha256")
                or not fixtures or m.get("provider_configuration") != config
                or m.get("dataset_sha256") != fixtures.get("synthetic-v2-dev.json")
                or not config.get("chat_deployment") or (config.get("embedding_provider") == "azure-openai"
                                                       and not config.get("embedding_deployment"))
                or not development_summary or development_summary.get("run_id") != m.get("run_id")
                or not development_summary["overall"]["task_accuracy_denominator"]):
            raise ValueError("freeze requires a matching completed, scored empirical development run")
        record = _envelope("frozen", config, m["run_id"], {
            "returned_models": (m.get("provider_usage") or {}).get("returned_models", {}),
            "scored_primary_trials": development_summary["overall"]["task_accuracy_denominator"],
        })
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def check_providers(
    *, live: bool, dimensions: int, timeout: float, generation: GenerationConfig = GenerationConfig(),
) -> tuple[dict, bool]:
    checked = {}
    deployments = {}
    for kind in ("generation", "embedding"):
        try:
            deployment = AzureDeployment.from_env(kind)
        except ValueError as error:
            checked[kind] = {"configured": False, "error": str(error)}
        else:
            deployments[kind] = deployment
            checked[kind] = {"configured": True, **deployment.manifest()}
    configured = len(deployments) == 2
    report = {
        "provider": "azure-openai", "live_requested": live, "live_executed": False, "deployments": checked,
        "generation": generation.model_dump(mode="json"),
    }
    if not live or not configured:
        return report, configured

    limits = ExecutionLimits(max_requests=2, timeout_seconds=timeout, max_retries=0)
    report["live_executed"] = True
    successful = True
    for kind, deployment in deployments.items():
        runtime = ProviderRuntime(limits)
        checked[kind].update(authenticated=None, deployment_accessible=None)
        try:
            client = create_client(deployment, timeout)
            with ExitStack() as stack:
                stack.callback(client.close)
                if kind == "generation":
                    result = AzureGeneration(deployment, generation, runtime, client).connectivity_probe()
                    checked[kind]["generation_outcome"] = result.provider_outcome
                    checked[kind]["response"] = result.provider_metadata
                    successful &= result.provider_outcome == "answered"
                else:
                    result = AzureEmbedding(deployment, dimensions, 1, runtime, client).embed("A blue notebook.")
                    checked[kind]["embedding_dimensions"] = result.vectors.size
        except (ProviderFailure, BudgetExceeded):
            successful = False
        except Exception:
            successful = False
            checked[kind]["error"] = "Azure configuration or SDK initialization failed"
        if runtime.attempts:
            event = runtime.attempts[-1]
            checked[kind]["attempt"] = event.model_dump(mode="json")
            checked[kind]["authenticated"] = (True if event.outcome in {"success", "filtered"}
                                              else False if event.http_status == 401 else None)
            checked[kind]["deployment_accessible"] = (True if event.outcome == "success"
                                                      else False if event.http_status == 404 else None)
    return report, successful

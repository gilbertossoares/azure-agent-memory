"""Local dataset tools and stub-mode benchmark execution."""

import argparse
import json
import sys
import tomllib
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from memory_lab.azure_providers import AZURE_EMBEDDING_DIMENSIONS, AZURE_SYSTEM_INSTRUCTIONS, AzureDeployment, GenerationConfig
from memory_lab.baselines import BASELINE_NAMES
from memory_lab.calibration import (
    ExternalOptions, check_providers, configuration_record, external_session, plan_run,
    verify_configuration, write_configuration,
)
from memory_lab.dataset import DatasetConfig
from memory_lab.dataset_v2 import DatasetV2, V2Config
from memory_lab.embeddings import DEFAULT_DIMENSIONS
from memory_lab.fixtures import (
    DEFAULT_DEV, DEFAULT_HELD_OUT, DatasetLike, compare_splits, fixture_split, frozen_checksum,
    load_fixture, quality_report, read_fixture,
)
from memory_lab.generator import generate_dataset
from memory_lab.generator_v2 import generate_v2
from memory_lab.models import Category, Strategy
from memory_lab.provider_runtime import ExecutionLimits, read_pricing
from memory_lab.reporting import RESULTS_ROOT, persist_run, read_summary, select_cases
from memory_lab.runner import RunnerConfig
from memory_lab.vector_memory import DEFAULT_TOP_K, TOP_K_SWEEP

DEFAULT_DATASET = Path("datasets/synthetic-v1.json")
REFERENCE_SHA256 = "75a48f226909e7c02290fae403ad476fb0de401889f4bc5c85477339a068b31a"
ADAPTER_NAMES = {**BASELINE_NAMES, "vector-memory": Strategy.VECTOR_MEMORY}


def summarize(dataset: DatasetLike) -> dict:
    return {
        "schema_version": dataset.schema_version,
        "split": fixture_split(dataset),
        "seed": dataset.config.seed,
        "users": len(dataset.users),
        "sessions": len(dataset.sessions),
        "cases": len(dataset.scenarios),
        "categories": dict(sorted(Counter(scenario.case.category for scenario in dataset.scenarios).items())),
        "history_sizes": dataset.config.history_sizes,
        "case_history_pairs": len(dataset.scenarios) * len(dataset.config.history_sizes),
    }


def write_dataset(dataset: DatasetLike, output: Path) -> None:
    payload = (dataset.model_dump_json(indent=2) + "\n").encode()
    v1 = output.resolve() == DEFAULT_DATASET.resolve()
    pinned = REFERENCE_SHA256 if v1 else frozen_checksum(output)
    if pinned is not None:
        if sha256(payload).hexdigest() != pinned:
            name = "V1" if v1 else output.name
            raise ValueError(f"{name} is frozen; use --output for a different dataset")
        if output.exists():
            if output.read_bytes() != payload:
                raise ValueError("frozen fixture differs from the reference; regenerate to a separate --output path")
            return
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="wb", dir=output.parent, delete=False)
    temp_path = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _history_size(value: str) -> int | str:
    return value if value == "all" else _positive_int(value)


def _decimal_arg(value: str) -> Decimal:
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("must be a decimal amount") from None


def _register_generation_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--generation-profile", choices=("conventional", "minimal"), default="conventional")
    temperature = parser.add_mutually_exclusive_group()
    temperature.add_argument("--temperature", type=float)
    temperature.add_argument("--omit-temperature", action="store_true")
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--max-output-tokens", type=_positive_int)
    parser.add_argument("--provider-seed", type=int, help="optional deployment-supported Chat Completions seed")
    parser.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high", "xhigh"))


def _generation_config(args: argparse.Namespace) -> GenerationConfig:
    overrides = {
        "temperature": args.temperature, "top_p": args.top_p,
        "max_output_tokens": args.max_output_tokens, "request_seed": args.provider_seed,
        "reasoning_effort": args.reasoning_effort,
    }
    values = {key: value for key, value in overrides.items() if value is not None}
    if args.omit_temperature:
        values["temperature"] = None
    return GenerationConfig(profile=args.generation_profile, **values)


def _register_benchmark_commands(commands) -> None:
    bench = commands.add_parser("benchmark", help="plan or run the native baselines")
    bench.add_argument("--adapter", choices=(*ADAPTER_NAMES, "all-baselines", "phase2-baselines"), required=True)
    bench.add_argument("--model", choices=("stub", "retrieval-only", "azure-openai"), default="stub")
    bench.add_argument("--embedding-provider", choices=("lexical", "azure-openai"), default="lexical")
    bench.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    bench.add_argument("--dataset-sha256", help="verify an alternate dataset against this digest")
    bench.add_argument("--allow-held-out", action="store_true", help="opt into held-out retrieval-only execution")
    bench.add_argument("--case", action="append", default=[], help="case ID (repeatable)")
    bench.add_argument("--category", type=Category, choices=list(Category), action="append", default=[])
    bench.add_argument("--history-size", type=_history_size, action="append",
                       help="configured size (repeatable) or all; defaults to all")
    bench.add_argument("--limit", type=_positive_int, help="sample across categories before repeating a category")
    bench.add_argument("--repetitions", type=_positive_int, default=1)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--context-budget-turns", type=_positive_int, default=200)
    bench.add_argument("--embedding-dimensions", type=_positive_int)
    bench.add_argument("--embedding-batch-size", type=_positive_int, default=32)
    cache = bench.add_mutually_exclusive_group()
    cache.add_argument("--embedding-cache", type=Path)
    cache.add_argument("--no-embedding-cache", action="store_true", help="disable the cache (default)")
    _register_generation_options(bench)
    bench.add_argument("--system-prompt", type=Path, help="use the same UTF-8 system prompt for every Azure generation probe")
    bench.add_argument("--dry-run", action="store_true", help="plan execution entirely offline")
    bench.add_argument("--allow-external", action="store_true", help="authorize Azure requests on the development split")
    bench.add_argument("--max-trials", type=_positive_int, default=18)
    bench.add_argument("--max-provider-requests", type=_positive_int, default=400)
    bench.add_argument("--max-generation-tokens", type=_positive_int, default=4000, help="total output token budget")
    bench.add_argument("--max-embedding-tokens", type=_positive_int, default=100_000)
    bench.add_argument("--max-estimated-cost", type=_decimal_arg)
    bench.add_argument("--request-timeout", type=float, default=30)
    bench.add_argument("--max-retries", type=int, default=1)
    bench.add_argument("--concurrency", type=int, choices=(1,), default=1)
    bench.add_argument("--pricing", type=Path)
    bench.add_argument("--write-candidate", type=Path, help="write the offline plan's candidate configuration")
    ranking = bench.add_mutually_exclusive_group()
    ranking.add_argument("--top-k", type=_positive_int, help=f"Vector Memory rank cutoff (default {DEFAULT_TOP_K})")
    ranking.add_argument("--top-k-sweep", action="store_true", help="run Vector Memory at K=1,3,5,10,20")
    ranking.add_argument("--paired-retrieval", action="store_true",
                         help="compare K=3 and K=5 using one batched retrieval per V2 development probe")
    bench.add_argument("--reuse-run", help="reuse a compatible single-K Vector Memory run in the sweep")
    bench.add_argument("--results-dir", type=Path, default=RESULTS_ROOT)

    results = commands.add_parser("results", help="inspect persisted stub-mode artifacts")
    actions = results.add_subparsers(dest="results_command", required=True)
    summary = actions.add_parser("summarize", help="show the saved aggregate for a run")
    summary.add_argument("--run-id", required=True)
    summary.add_argument("--results-dir", type=Path, default=RESULTS_ROOT)


def _register_provider_commands(commands) -> None:
    providers = commands.add_parser("providers", help="validate or probe Azure provider configuration")
    provider_actions = providers.add_subparsers(dest="provider_action", required=True)
    check = provider_actions.add_parser("check")
    check.add_argument("--provider", choices=("azure-openai",), required=True)
    check.add_argument("--live", action="store_true")
    check.add_argument("--embedding-dimensions", type=_positive_int, default=AZURE_EMBEDDING_DIMENSIONS)
    check.add_argument("--request-timeout", type=float, default=30)
    _register_generation_options(check)
    config = commands.add_parser("configuration", help="verify or finalize candidate evaluation settings")
    configure = config.add_subparsers(dest="configuration_action", required=True)
    verify = configure.add_parser("verify")
    verify.add_argument("--file", type=Path, required=True)
    freeze = configure.add_parser("freeze")
    freeze.add_argument("--candidate", type=Path, required=True)
    freeze.add_argument("--development-run", required=True)
    freeze.add_argument("--results-dir", type=Path, default=RESULTS_ROOT)
    freeze.add_argument("--output", type=Path, required=True)


def _register_dataset_commands(commands) -> None:
    dataset = commands.add_parser("dataset", help="audit dataset structure and split independence")
    actions = dataset.add_subparsers(dest="dataset_action", required=True)
    report = actions.add_parser("report", help="show structural metrics without individual answers")
    report.add_argument("--dataset", type=Path, default=DEFAULT_DEV)
    compare = actions.add_parser("compare-splits", help="check V2 split independence")
    compare.add_argument("--development", type=Path, default=DEFAULT_DEV)
    compare.add_argument("--held-out", type=Path, default=DEFAULT_HELD_OUT)


def _dataset_command(args: argparse.Namespace) -> dict:
    if args.dataset_action == "report":
        dataset, digest = read_fixture(args.dataset)
        if isinstance(dataset, DatasetV2):
            return quality_report(dataset, digest)
        return {**summarize(dataset), "sha256": digest}
    dev, dev_sha = read_fixture(args.development)
    held_out, held_sha = read_fixture(args.held_out)
    if not isinstance(dev, DatasetV2) or not isinstance(held_out, DatasetV2):
        raise ValueError("compare-splits requires two V2 datasets")
    return {**compare_splits(dev, held_out), "sha256": {"development": dev_sha, "held_out": held_sha}}


def _run_benchmark(args: argparse.Namespace) -> int:
    payload = args.dataset.read_bytes()
    digest = sha256(payload).hexdigest()
    if args.dataset.resolve() == DEFAULT_DATASET.resolve() and digest != REFERENCE_SHA256:
        raise ValueError(f"frozen V1 dataset checksum mismatch: got {digest}")
    if args.dataset_sha256 is not None and digest != args.dataset_sha256.casefold():
        raise ValueError(f"dataset checksum mismatch: got {digest}")
    pinned = frozen_checksum(args.dataset)
    if pinned is not None and pinned != digest:
        raise ValueError(f"frozen fixture checksum mismatch: got {digest}")
    dataset = load_fixture(payload)
    split = fixture_split(dataset)
    external = args.model == "azure-openai" or args.embedding_provider == "azure-openai"
    if split == "held_out" and not args.allow_held_out:
        raise ValueError("held-out benchmark execution requires --allow-held-out")
    if external and split != "development" and not args.dry_run:
        raise ValueError("Azure execution is available only on the development split in Phase 3C")
    if external and not args.dry_run and not args.allow_external:
        raise ValueError("external requests require --allow-external")
    if args.write_candidate is not None and not args.dry_run:
        raise ValueError("--write-candidate requires --dry-run")
    history_sizes = args.history_size or ["all"]
    if history_sizes == ["all"]:
        selected_sizes = dataset.config.history_sizes
    elif any(size not in dataset.config.history_sizes for size in history_sizes):
        raise ValueError("select configured history sizes or use all by itself")
    else:
        selected_sizes = tuple(dict.fromkeys(history_sizes))
    cases = select_cases(dataset, tuple(args.case), tuple(args.category), args.limit)
    if args.adapter == "all-baselines":
        strategies = tuple(ADAPTER_NAMES.values())
    elif args.adapter == "phase2-baselines":
        strategies = tuple(BASELINE_NAMES.values())
    else:
        strategies = (ADAPTER_NAMES[args.adapter],)
    if args.top_k_sweep and strategies != (Strategy.VECTOR_MEMORY,):
        raise ValueError("--top-k-sweep requires --adapter vector-memory")
    if args.reuse_run and not args.top_k_sweep:
        raise ValueError("--reuse-run requires --top-k-sweep")
    if args.top_k is not None and Strategy.VECTOR_MEMORY not in strategies:
        raise ValueError("--top-k requires Vector Memory")
    vector = Strategy.VECTOR_MEMORY in strategies
    if args.embedding_provider == "azure-openai" and not vector:
        raise ValueError("Azure embeddings require Vector Memory")
    if external and args.reuse_run:
        raise ValueError("external calibration runs cannot reuse old trial rows")
    if args.embedding_cache is not None and args.embedding_provider != "azure-openai":
        raise ValueError("--embedding-cache requires Azure embeddings")
    if args.system_prompt is not None and args.model != "azure-openai":
        raise ValueError("--system-prompt requires Azure generation")
    if args.paired_retrieval and (
        split != "development" or dataset.schema_version != 2 or strategies != (Strategy.VECTOR_MEMORY,)
        or args.model != "retrieval-only" or args.embedding_provider != "azure-openai"
    ):
        raise ValueError("--paired-retrieval requires V2 development, Vector Memory, retrieval-only mode and Azure embeddings")
    top_k_values = ((3, 5) if args.paired_retrieval else
                    TOP_K_SWEEP if args.top_k_sweep else ((args.top_k or DEFAULT_TOP_K,) if vector else ()))
    dimensions = args.embedding_dimensions or (
        AZURE_EMBEDDING_DIMENSIONS if args.embedding_provider == "azure-openai" else DEFAULT_DIMENSIONS
    )
    config = RunnerConfig(
        seed=args.seed, repetitions=args.repetitions, max_context_turns=args.context_budget_turns,
        embedding_dimensions=dimensions,
    )
    if not external and not args.dry_run:
        directory, manifest = persist_run(
            dataset, digest, cases, strategies, selected_sizes, config, args.results_dir,
            top_k_values=top_k_values, reuse_run=args.reuse_run, allow_held_out=args.allow_held_out,
            force_retrieval_only=args.model == "retrieval-only",
        )
    else:
        options, diagnostics = _external_options(args, dimensions)
        plan = plan_run(
            dataset, digest, cases, strategies, selected_sizes, top_k_values, repetitions=args.repetitions,
            seed=args.seed, context_budget=args.context_budget_turns, model=args.model,
            embeddings=args.embedding_provider, options=options,
            paired_retrieval=args.paired_retrieval,
        )
        record = configuration_record(
            plan, model=args.model, embeddings=args.embedding_provider, context_budget=args.context_budget_turns,
            seed=args.seed, options=options,
        )
        if args.dry_run:
            plan.update(configuration_state="candidate", live_executed=False, configuration_diagnostics=diagnostics)
            if args.write_candidate:
                plan["configuration_sha256"] = write_configuration(args.write_candidate, record)["sha256"]
            print(json.dumps(plan, indent=2))
            return 0
        with external_session(options, record, authorized=args.allow_external) as session:
            directory, manifest = persist_run(
                dataset, digest, cases, strategies, selected_sizes, config, args.results_dir,
                top_k_values=top_k_values, external=session, allow_external=args.allow_external,
                force_retrieval_only=args.model == "retrieval-only",
                paired_retrieval=args.paired_retrieval,
            )
    print(json.dumps({
        "run_id": manifest.run_id, "execution_mode": manifest.model_execution_mode,
        "non_empirical": manifest.non_empirical, "status": manifest.status, "path": str(directory),
    }))
    return int(manifest.status != "completed")


def _external_options(args: argparse.Namespace, dimensions: int) -> tuple[ExternalOptions, dict]:
    deployments, diagnostics = {}, {}
    for kind, selected in (("generation", args.model), ("embedding", args.embedding_provider)):
        if selected != "azure-openai":
            continue
        try:
            deployments[kind] = AzureDeployment.from_env(kind)
        except ValueError as error:
            if not args.dry_run:
                raise
            diagnostics[kind] = str(error)
    prompt = args.system_prompt.read_text(encoding="utf-8").strip() if args.system_prompt else AZURE_SYSTEM_INSTRUCTIONS
    if not prompt:
        raise ValueError("Azure system prompt must be nonempty")
    options = ExternalOptions(
        generation=_generation_config(args),
        limits=ExecutionLimits(
            max_trials=args.max_trials, max_requests=args.max_provider_requests,
            max_generation_tokens=args.max_generation_tokens, max_embedding_tokens=args.max_embedding_tokens,
            max_estimated_cost=args.max_estimated_cost, timeout_seconds=args.request_timeout,
            max_retries=args.max_retries, concurrency=args.concurrency,
        ),
        dimensions=dimensions, embedding_batch_size=args.embedding_batch_size, cache_path=args.embedding_cache,
        pricing=read_pricing(args.pricing), chat_deployment=deployments.get("generation"),
        embedding_deployment=deployments.get("embedding"), system_instructions=prompt,
    )
    if options.limits.max_estimated_cost is not None and options.pricing is None:
        raise ValueError("--max-estimated-cost requires --pricing")
    if options.embedding_batch_size > 2048:
        raise ValueError("embedding batch size cannot exceed 2048")
    return options, diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="memory-lab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="generate a deterministic dataset JSON file")
    generate.add_argument("--config", type=Path, help="TOML file with seed and history_sizes")
    generate.add_argument("--seed", type=int, help="override the configured seed")
    generate.add_argument("--history-sizes", type=int, nargs="+", help="override the configured sizes")
    generate.add_argument("--output", type=Path)
    inspect = commands.add_parser("inspect", help="show dataset composition or a case")
    inspect.add_argument("path", type=Path, nargs="?")
    inspect.add_argument("--case", help="case ID to inspect")
    inspect.add_argument("--history-size", type=int, help="include a case's replay at this size")
    validate = commands.add_parser("validate", help="check the dataset schema and invariants")
    validate.add_argument("path", type=Path, nargs="?")
    validate.add_argument("--dataset", type=Path)
    _register_benchmark_commands(commands)
    _register_dataset_commands(commands)
    _register_provider_commands(commands)
    args = parser.parse_args(argv)

    if args.command == "inspect" and args.history_size is not None and args.case is None:
        parser.error("--history-size requires --case")
    try:
        if args.command == "benchmark":
            return _run_benchmark(args)
        if args.command == "providers":
            limits = ExecutionLimits(timeout_seconds=args.request_timeout)
            report, ready = check_providers(
                live=args.live, dimensions=args.embedding_dimensions, timeout=limits.timeout_seconds,
                generation=_generation_config(args),
            )
            print(json.dumps(report, indent=2))
            return int(not ready)
        if args.command == "configuration":
            if args.configuration_action == "verify":
                print(json.dumps(verify_configuration(args.file), indent=2))
                return 0
            candidate = verify_configuration(args.candidate)
            if candidate["state"] != "candidate":
                raise ValueError("freeze requires a candidate configuration")
            summary = read_summary(args.results_dir, args.development_run)
            manifest = json.loads((args.results_dir / args.development_run / "manifest.json").read_text())
            record = write_configuration(
                args.output, candidate["configuration"], development_manifest=manifest, development_summary=summary,
            )
            print(json.dumps(record, indent=2))
            return 0
        if args.command == "results":
            print(json.dumps(read_summary(args.results_dir, args.run_id), indent=2))
            return 0
        if args.command == "dataset":
            print(json.dumps(_dataset_command(args), indent=2))
            return 0
        if args.command == "generate":
            config = tomllib.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
            if args.seed is not None:
                config["seed"] = args.seed
            if args.history_sizes is not None:
                config["history_sizes"] = args.history_sizes
            schema_version = config.pop("schema_version", 1)
            if schema_version == 2:
                dataset = generate_v2(V2Config.model_validate(config))
                default_output = DEFAULT_DEV if dataset.config.split == "development" else DEFAULT_HELD_OUT
            elif schema_version == 1:
                dataset = generate_dataset(DatasetConfig.model_validate(config))
                default_output = DEFAULT_DATASET
            else:
                raise ValueError(f"unsupported generator schema {schema_version}")
            output = args.output or default_output
            write_dataset(dataset, output)
            print(f"Generated {len(dataset.scenarios)} cases in {output}")
            return 0

        path = (args.dataset if args.command == "validate" else None) or args.path or DEFAULT_DATASET
        dataset, digest = read_fixture(path)
        if path.resolve() == DEFAULT_DATASET.resolve() and digest != REFERENCE_SHA256:
            raise ValueError(f"frozen V1 dataset checksum mismatch: got {digest}")
        if args.command == "validate":
            print(f"Valid dataset with {len(dataset.scenarios)} cases and {len(dataset.users)} users")
            return 0

        if args.case is None:
            details = summarize(dataset)
        else:
            if fixture_split(dataset) == "held_out":
                raise ValueError("held-out inspection supports aggregate reports only")
            details = dataset.scenario(args.case).case.model_dump(mode="json")
            if args.history_size is not None:
                details["history"] = [
                    turn.model_dump(mode="json") for turn in dataset.replay(args.case, args.history_size)
                ]
        print(json.dumps(details, indent=2))
        return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

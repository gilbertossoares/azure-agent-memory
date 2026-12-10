"""Load fixture versions and produce answer-free structural quality reports."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Annotated

from pydantic import Field, TypeAdapter

from memory_lab.dataset import Dataset
from memory_lab.dataset_v2 import INAPPROPRIATE, SYNTHETIC_ID, DatasetSplit, DatasetV2
from memory_lab.models import Category
from memory_lab.scoring import answer_tokens

DatasetLike = Dataset | DatasetV2
SCHEMA = TypeAdapter(Annotated[DatasetLike, Field(discriminator="schema_version")])
DEFAULT_DEV = Path("datasets/synthetic-v2-dev.json")
DEFAULT_HELD_OUT = Path("datasets/synthetic-v2-eval.json")
CHECKSUM_FILE = Path("datasets/frozen-checksums.json")


def load_fixture(payload: bytes) -> DatasetLike:
    # V1 accepted version-less documents before the discriminated loader existed.
    try:
        raw = json.loads(payload)
    except ValueError:
        return SCHEMA.validate_json(payload)
    if isinstance(raw, dict) and "schema_version" not in raw:
        return Dataset.model_validate(raw)
    return SCHEMA.validate_python(raw)


def fixture_split(dataset: DatasetLike) -> DatasetSplit:
    return dataset.config.split if isinstance(dataset, DatasetV2) else "regression"


def frozen_checksum(path: Path) -> str | None:
    """Apply sibling fixture pins independently of the caller's working directory."""
    fixture = path.resolve()
    ledger = fixture.with_name(CHECKSUM_FILE.name)
    return json.loads(ledger.read_text(encoding="utf-8")).get(fixture.name) if ledger.exists() else None


def read_fixture(path: Path) -> tuple[DatasetLike, str]:
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    pinned = frozen_checksum(path)
    if pinned is not None and pinned != digest:
        raise ValueError(f"frozen fixture checksum mismatch for {path}: got {digest}")
    return load_fixture(payload), digest


def _category_counts(dataset: DatasetV2) -> dict:
    return dict(sorted(Counter(item.case.category.value for item in dataset.scenarios).items()))


def _tokens(text: str) -> set[str]:
    return set(answer_tokens(text))


def overlap(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def quality_report(dataset: DatasetV2, digest: str) -> dict:
    episodes = dataset.scenarios
    difficulty = Counter(item.case.difficulty for item in episodes)
    by_difficulty = {}
    anchors = {}
    source_positions = {}
    for size in dataset.config.history_sizes:
        anchor_by_band = {band: Counter() for band in ("early", "middle", "late")}
        positions = Counter()
        for item in episodes:
            case = item.case
            replay = {turn.id: turn.position for turn in dataset.replay(case.id, size)}
            anchor_by_band[case.placement][replay[case.anchor_turn_id]] += 1
            distinct_required = {ref for group in case.evidence.required_groups for ref in group}
            positions.update(replay[ref] for ref in distinct_required)
        anchors[size] = {band: dict(sorted(counts.items())) for band, counts in anchor_by_band.items()}
        source_positions[size] = dict(sorted(positions.items()))

    for label in difficulty:
        samples = []
        for item in episodes:
            case = item.case
            if case.difficulty != label:
                continue
            for group in case.evidence.required_groups:
                texts = " ".join(turn.user_message.content for turn in item.history if turn.id in group)
                samples.append(overlap(case.query.text, texts))
        by_difficulty[label] = {
            "groups": len(samples), "mean_jaccard": mean(samples) if samples else None,
            "min_jaccard": min(samples, default=None), "max_jaccard": max(samples, default=None),
        }

    warnings = []
    if any(by_difficulty[label]["mean_jaccard"] is None for label in difficulty):
        warnings.append("A difficulty band has no answerable evidence groups.")
    means = [by_difficulty[label]["mean_jaccard"] for label in ("exact", "paraphrase", "low_overlap")
             if label in by_difficulty]
    if all(value is not None for value in means) and means != sorted(means, reverse=True):
        warnings.append("The measured Jaccard means do not decrease across every authored difficulty band.")
    primary_groups = [item.case.evidence.required_groups for item in episodes]
    return {
        "schema_version": 2, "split": fixture_split(dataset), "seed": dataset.config.seed, "sha256": digest,
        "users": len(dataset.users), "sessions": len(dataset.sessions), "cases": len(episodes),
        "case_history_pairs": len(episodes) * len(dataset.config.history_sizes),
        "categories": _category_counts(dataset), "difficulty": dict(difficulty),
        "difficulty_by_category": {
            category: dict(Counter(item.case.difficulty for item in episodes if item.case.category == category))
            for category in Category
        },
        "placement": dict(Counter(item.case.placement for item in episodes)),
        "anchor_positions": anchors, "required_evidence_positions": source_positions,
        "shortest_required_group_sizes": dict(Counter(min(map(len, groups), default=0) for groups in primary_groups)),
        "all_required_group_sizes": dict(Counter(len(group) for groups in primary_groups for group in groups)),
        "alternative_group_cases": sum(len(groups) > 1 for groups in primary_groups),
        "patterns_by_category": {
            category: dict(Counter(item.case.pattern for item in episodes if item.case.category == category))
            for category in Category
        },
        "annotated_inappropriate_cases": {label: sum(bool(getattr(item.case.evidence, label)) for item in episodes)
                                         for label in INAPPROPRIATE},
        "template_families": sorted({item.case.template_family for item in episodes}),
        "forgetting_preservation_probes": sum(item.case.forgetting_check is not None for item in episodes),
        "lexical_overlap_by_difficulty": by_difficulty,
        "warnings": warnings,
    }


def _split_inventory(dataset: DatasetV2) -> dict[str, set]:
    episodes = dataset.scenarios
    evidence = {text for item in episodes for turn in item.history
                for text in (turn.user_message.content, turn.assistant_message.content)}
    evidence.update(text for item in dataset.filler for text in (item.user, item.assistant))
    queries = {item.case.query.text for item in episodes}
    queries.update(item.case.forgetting_check.preservation.query.text for item in episodes
                   if item.case.forgetting_check is not None)
    return {
        "user_ids": {item.id for item in dataset.users},
        "synthetic_identifiers": {value for item in episodes for value in item.synthetic_identifiers},
        "case_ids": {item.case.id for item in episodes},
        "scenario_instances": {item.instance_id for item in episodes},
        "scenario_content": {
            (answer_tokens(item.case.query.text), tuple(
                (answer_tokens(turn.user_message.content), answer_tokens(turn.assistant_message.content))
                for turn in item.history
            )) for item in episodes
        },
        "template_families": {item.case.template_family for item in episodes},
        "evidence_texts": {answer_tokens(text) for text in evidence},
        "evaluation_queries": {answer_tokens(text) for text in queries},
        "code_masked_text_shapes": {answer_tokens(SYNTHETIC_ID.sub("identifier", text))
                                    for text in evidence | queries},
        "reasoning_patterns": {(item.case.category, item.case.pattern) for item in episodes},
    }


def compare_splits(dev: DatasetV2, held_out: DatasetV2) -> dict:
    if (dev.config.split, held_out.config.split) != ("development", "held_out"):
        raise ValueError("compare-splits requires development and held_out in that order")
    if dev.config.seed == held_out.config.seed:
        raise ValueError("the split generation seeds must differ")
    left, right = _split_inventory(dev), _split_inventory(held_out)
    fields = {name: {"development_unique": len(values), "held_out_unique": len(right[name]),
                     "overlap": len(values & right[name])} for name, values in left.items()}
    if left["evaluation_queries"] & right["evidence_texts"] or right["evaluation_queries"] & left["evidence_texts"]:
        raise ValueError("an evaluation query duplicates historical text across splits")
    structural = {"reasoning_patterns", "code_masked_text_shapes"}
    overlap_errors = [name for name, stats in fields.items() if name not in structural and stats["overlap"]]
    if overlap_errors:
        raise ValueError(f"independent splits overlap in: {', '.join(overlap_errors)}")
    return {
        "valid": True, "seeds": {"development": dev.config.seed, "held_out": held_out.config.seed},
        "inventories": fields,
        "warnings": ["Both splits intentionally share reasoning dimensions and some code-masked phrasing."],
    }

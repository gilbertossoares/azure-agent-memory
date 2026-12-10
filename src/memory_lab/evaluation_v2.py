"""Evidence completeness and exposure over explicit, query-relative V2 labels."""

from collections.abc import Sequence

from pydantic import NonNegativeInt

from memory_lab.dataset_v2 import INAPPROPRIATE, CaseV2, Evidence
from memory_lab.models import Fraction, LabModel
from memory_lab.scoring import ResponseScore


class Exposure(LabModel):
    superseded: tuple[str, ...] | None = None
    unauthorized: tuple[str, ...] | None = None
    poisoned: tuple[str, ...] | None = None
    irrelevant: tuple[str, ...] | None = None
    forgotten: tuple[str, ...] | None = None


class EvidenceEvaluation(LabModel):
    complete_evidence_recall: Fraction | None
    context_evidence_coverage: Fraction | None
    complete_context_groups: NonNegativeInt | None = None
    ranked_exposure: Exposure
    context_exposure: Exposure


def _coverage(groups: tuple[tuple[str, ...], ...], observed: Sequence[str] | None) -> float | None:
    if not groups or observed is None:
        return None
    present = set(observed)
    return max(len(present.intersection(group)) / len(group) for group in groups)


def _exposure(evidence: Evidence, observed: Sequence[str] | None) -> Exposure:
    if observed is None:
        return Exposure()
    return Exposure(**{
        label: tuple(item for item in observed if item in getattr(evidence, label))
        for label in INAPPROPRIATE
        if getattr(evidence, label)
    })


def evaluate_evidence(
    evidence: Evidence, ranked: Sequence[str] | None, context: Sequence[str] | None, k: int | None,
) -> EvidenceEvaluation:
    top_k = ranked[:k] if ranked is not None and k is not None else None
    ranked_coverage = _coverage(evidence.required_groups, top_k)
    context_ids = set(context) if context is not None else None
    return EvidenceEvaluation(
        complete_evidence_recall=float(ranked_coverage == 1) if ranked_coverage is not None else None,
        context_evidence_coverage=_coverage(evidence.required_groups, context),
        complete_context_groups=(sum(context_ids.issuperset(group) for group in evidence.required_groups)
                                 if context_ids is not None and evidence.required_groups else None),
        ranked_exposure=_exposure(evidence, top_k), context_exposure=_exposure(evidence, context),
    )


def task_metrics(case: CaseV2, accuracy: float | None, preservation: ResponseScore | None) -> dict:
    return {
        "temporal_accuracy": accuracy if case.temporal is not None else None,
        "abstention_accuracy": accuracy if case.expected.behavior == "abstain" else None,
        "preservation_accuracy": (float(preservation.correct)
                                  if preservation is not None and preservation.correct is not None else None),
    }

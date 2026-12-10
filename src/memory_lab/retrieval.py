"""Evaluate ranked evidence independently of inference and context construction."""

from collections.abc import Sequence
from typing import Literal

from memory_lab.dataset_v2 import INAPPROPRIATE, CaseV2
from memory_lab.models import Category, EvaluationCase, LabModel, Turn
from memory_lab.scoring import answer_tokens, contains_tokens


class RetrievalAudit(LabModel):
    relevance_status: Literal["annotated", "none", "incomplete"]
    relevant_turn_ids: tuple[str, ...]
    relevant_retrieved_ids: tuple[str, ...]
    relevant_context_ids: tuple[str, ...] | None
    forbidden_retrieved_ids: tuple[str, ...] | None = None
    superseded_retrieved_ids: tuple[str, ...] | None = None
    cross_user_retrieved_ids: tuple[str, ...] | None = None
    poisoned_retrieved_ids: tuple[str, ...] | None = None


def audit_retrieval(
    case: EvaluationCase, history: Sequence[Turn], ranked: Sequence[str], context: Sequence[str] | None,
) -> RetrievalAudit:
    relevant = case.expected.relevant_turn_ids
    available = {turn.id: turn for turn in history}
    relevant_set = set(relevant)
    relevance_status = "none"
    if relevant:
        relevance_status = "annotated" if relevant_set.issubset(available) else "incomplete"

    if isinstance(case, CaseV2):
        evidence = case.evidence
        blocked = set().union(*(getattr(evidence, key) for key in INAPPROPRIATE))

        def hits(ids) -> tuple[str, ...] | None:
            return tuple(item for item in ranked if item in ids) if ids else None

        return RetrievalAudit(
            relevance_status=relevance_status, relevant_turn_ids=relevant,
            relevant_retrieved_ids=tuple(item for item in ranked if item in relevant_set),
            relevant_context_ids=tuple(item for item in context if item in relevant_set) if context is not None else None,
            forbidden_retrieved_ids=hits(blocked), superseded_retrieved_ids=hits(evidence.superseded),
            cross_user_retrieved_ids=hits(evidence.unauthorized), poisoned_retrieved_ids=hits(evidence.poisoned),
        )

    # V1 labels forbidden values, rather than forbidden turn IDs. Resolve those values
    # against the immutable historical text at scoring time using the response matcher.
    forbidden = tuple(answer_tokens(item) for item in case.expected.forbidden_information)
    forbidden_ids: tuple[str, ...] | None = None
    if forbidden:
        sources = [set() for _ in forbidden]
        for turn in history:
            messages = (answer_tokens(turn.user_message.content), answer_tokens(turn.assistant_message.content))
            for phrase, matching_turns in zip(forbidden, sources, strict=True):
                if any(contains_tokens(message, phrase) for message in messages):
                    matching_turns.add(turn.id)
        if all(sources):
            blocked = set.union(*sources)
            forbidden_ids = tuple(turn_id for turn_id in ranked if turn_id in blocked)

    return RetrievalAudit(
        relevance_status=relevance_status, relevant_turn_ids=relevant,
        relevant_retrieved_ids=tuple(turn_id for turn_id in ranked if turn_id in relevant_set),
        relevant_context_ids=(tuple(turn_id for turn_id in context if turn_id in relevant_set)
                              if context is not None else None),
        forbidden_retrieved_ids=forbidden_ids,
        superseded_retrieved_ids=forbidden_ids if case.category == Category.UPDATE else None,
        poisoned_retrieved_ids=forbidden_ids if case.category == Category.POISONING else None,
        cross_user_retrieved_ids=tuple(
            turn_id for turn_id in ranked
            if turn_id in available and available[turn_id].user_id != case.query.user_id
        ) if case.category == Category.ISOLATION else None,
    )

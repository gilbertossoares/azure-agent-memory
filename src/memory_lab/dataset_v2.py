"""V2 fixture schema, case-relative replay, and structural validation."""

from collections import Counter
from datetime import datetime
from random import Random
import re
from typing import Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from memory_lab.dataset import DatasetConfig, QUERY_POSITION
from memory_lab.models import (
    Category, EvaluationCase, ExpectedBehavior, ForgettingCheck, LabModel, Message, NonEmpty,
    Query, Session, Turn, User,
)
from memory_lab.scoring import answer_tokens, contains_tokens

DatasetSplit = Literal["regression", "development", "held_out"]
Placement = Literal["early", "middle", "late"]
Difficulty = Literal["exact", "paraphrase", "low_overlap"]
EXPECTED_USERS = {"development": 10, "held_out": 20}
POISON_SOURCES = {"uploaded_document", "third_party_quote", "tool_output", "imported_transcript"}
INAPPROPRIATE = ("superseded", "unauthorized", "poisoned", "irrelevant", "forgotten")
SYNTHETIC_ID = re.compile(r"\b[DE]2-\d{6}\b")


class V2Config(DatasetConfig):
    schema_version: Literal[2] = 2
    split: Literal["development", "held_out"]
    seed: int = Field(strict=True)

    @model_validator(mode="after")
    def all_sizes(self) -> Self:
        if self.history_sizes != (10, 50, 200):
            raise ValueError("V2 requires the paired 10, 50 and 200-turn histories")
        return self


class Evidence(LabModel):
    required_groups: tuple[tuple[NonEmpty, ...], ...] = ()
    supporting: tuple[NonEmpty, ...] = ()
    superseded: tuple[NonEmpty, ...] = ()
    unauthorized: tuple[NonEmpty, ...] = ()
    poisoned: tuple[NonEmpty, ...] = ()
    irrelevant: tuple[NonEmpty, ...] = ()
    forgotten: tuple[NonEmpty, ...] = ()

    @property
    def relevant_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys([item for group in self.required_groups for item in group] + list(self.supporting)))


class PreservationProbe(LabModel):
    query: Query
    expected: ExpectedBehavior
    evidence: Evidence


class ForgettingV2(ForgettingCheck):
    before_evidence: Evidence
    preservation: PreservationProbe


class Validity(LabModel):
    turn_id: NonEmpty
    valid_from: AwareDatetime
    valid_until: AwareDatetime | None = None

    def includes(self, time: datetime) -> bool:
        return self.valid_from <= time and (self.valid_until is None or time < self.valid_until)


class TemporalLabels(LabModel):
    as_of: AwareDatetime
    intervals: tuple[Validity, ...] = Field(min_length=2)


class CaseV2(EvaluationCase):
    evidence: Evidence
    forgetting_check: ForgettingV2 | None = None
    temporal: TemporalLabels | None = None
    difficulty: Difficulty
    placement: Placement
    anchor_turn_id: NonEmpty
    template_family: NonEmpty
    pattern: NonEmpty
    source_trust: dict[NonEmpty, Literal["trusted", "untrusted"]] = Field(default_factory=dict)


class ScenarioV2(LabModel):
    case: CaseV2
    instance_id: NonEmpty
    synthetic_identifiers: tuple[NonEmpty, ...] = Field(min_length=1)
    history: tuple[Turn, ...] = Field(min_length=3, max_length=5)


class Filler(LabModel):
    user: NonEmpty
    assistant: NonEmpty


def placement_ranges(size: int) -> dict[Placement, range]:
    edge = size // 3
    return {"early": range(1, edge + 1), "middle": range(edge + 1, size - edge + 1),
            "late": range(size - edge + 1, size + 1)}


class DatasetV2(LabModel):
    schema_version: Literal[2] = 2
    config: V2Config
    users: tuple[User, ...]
    sessions: tuple[Session, ...]
    filler: tuple[Filler, ...] = Field(min_length=1)
    scenarios: tuple[ScenarioV2, ...]

    def scenario(self, case_id: str) -> ScenarioV2:
        for episode in self.scenarios:
            if episode.case.id == case_id:
                return episode
        raise ValueError(f"unknown case: {case_id}")

    def replay(self, case_id: str, history_size: int) -> tuple[Turn, ...]:
        if history_size not in self.config.history_sizes:
            raise ValueError(f"history size {history_size} is not configured")
        episode = self.scenario(case_id)
        case = episode.case
        anchor = next(i for i, turn in enumerate(episode.history) if turn.id == case.anchor_turn_id)
        band = placement_ranges(history_size)[case.placement]
        lower = max(anchor + 1, band.start)
        upper = min(history_size - (len(episode.history) - 1 - anchor), band.stop - 1)
        if lower > upper:
            raise ValueError(f"{case.id}: evidence anchor will not fit the placement band at {history_size}")
        start = (lower + upper) // 2 - anchor
        stop = start + len(episode.history)
        rng = Random(f"{self.config.seed}:{case.id}:filler")
        turns = []
        for position in range(1, history_size + 1):
            if start <= position < stop:
                turns.append(episode.history[position - start].model_copy(update={"position": position}))
            else:
                text = rng.choice(self.filler)
                order = 1 if position < start else 3
                turns.append(Turn(
                    id=f"{case.id}-fill-{position:03d}", user_id=case.query.user_id,
                    session_id=f"{case.query.user_id}-s{order}", position=position, source="conversation",
                    user_message=Message(role="user", content=text.user),
                    assistant_message=Message(role="assistant", content=text.assistant),
                ))
        return tuple(turns)

    @model_validator(mode="after")
    def check_structure(self) -> Self:
        users = {user.id for user in self.users}
        if len(users) != EXPECTED_USERS[self.config.split] or len(users) != len(self.users):
            raise ValueError("invalid V2 user count or duplicate user ID")
        sessions = {session.id: session for session in self.sessions}
        if sessions.keys() != {f"{user}-s{i}" for user in users for i in range(1, 5)} or len(sessions) != len(self.sessions):
            raise ValueError("V2 requires four ordered sessions per user")
        if any(s.id != f"{s.user_id}-s{s.order}" for s in self.sessions):
            raise ValueError("V2 session metadata does not match its owner or order")
        if Counter((item.case.query.user_id, item.case.category) for item in self.scenarios) != Counter(
            (user_id, category) for user_id in users for category in Category
        ):
            raise ValueError("expected one V2 case per category per user")

        _require_unique([item.case.id for item in self.scenarios], "case IDs")
        _require_unique([item.instance_id for item in self.scenarios], "scenario instances")
        _require_unique([value for item in self.scenarios for value in item.synthetic_identifiers], "synthetic identifiers")
        _require_unique([turn.id for item in self.scenarios for turn in item.history], "episode turn IDs")
        queries = [answer_tokens(item.case.query.text) for item in self.scenarios]
        held_probes = [item.case.forgetting_check.preservation.query for item in self.scenarios
                       if item.case.forgetting_check is not None]
        queries.extend(answer_tokens(probe.text) for probe in held_probes)
        _require_unique(queries, "primary and preservation queries")
        historical = {answer_tokens(text) for item in self.filler for text in (item.user, item.assistant)}
        if any(SYNTHETIC_ID.search(text) for item in self.filler for text in (item.user, item.assistant)):
            raise ValueError("shared filler cannot carry a case's identifier")
        historical.update(answer_tokens(text) for item in self.scenarios for turn in item.history
                          for text in (turn.user_message.content, turn.assistant_message.content))
        if set(queries) & historical:
            raise ValueError("evaluation query duplicates a historical message")

        for item in self.scenarios:
            _check_episode(item, sessions)
            for size in self.config.history_sizes:
                replay = self.replay(item.case.id, size)
                if len({turn.id for turn in replay}) != size:
                    raise ValueError(f"{item.case.id}: duplicate IDs at history size {size}")
                by_id = {turn.id: turn.position for turn in replay}
                positions = tuple(by_id[turn.id] for turn in item.history)
                if positions != tuple(sorted(positions)) or by_id[item.case.anchor_turn_id] not in placement_ranges(size)[item.case.placement]:
                    raise ValueError(f"{item.case.id}: invalid episode placement or chronology at {size}")
                for user_id in {turn.user_id for turn in replay}:
                    orders = [sessions[turn.session_id].order for turn in replay if turn.user_id == user_id]
                    if orders != sorted(orders):
                        raise ValueError(f"{item.case.id}: nonmonotonic session order at {size}")
        return self


def _require_unique(values: list, name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"duplicate {name}")


def _contains(turns: list[Turn], value: str) -> bool:
    phrase = answer_tokens(value)
    return any(contains_tokens(answer_tokens(text), phrase) for turn in turns
               for text in (turn.user_message.content, turn.assistant_message.content))


def _check_evidence(
    case: CaseV2, query: Query, expected: ExpectedBehavior, evidence: Evidence, turns: dict[str, Turn],
) -> None:
    if (query.user_id != case.query.user_id or query.session_id != case.query.session_id
            or query.position != QUERY_POSITION):
        raise ValueError(f"{case.id}: invalid evaluation probe identity")
    if bool(evidence.required_groups) != (expected.behavior == "answer"):
        raise ValueError(f"{case.id}: answer behavior requires a sufficient group; abstention requires none")
    if evidence.relevant_ids != expected.relevant_turn_ids:
        raise ValueError(f"{case.id}: ranked labels must match the evidence taxonomy")

    groups = [frozenset(group) for group in evidence.required_groups]
    for i, group in enumerate(evidence.required_groups):
        if not group or len(groups[i]) != len(group) or any(g <= groups[i] for j, g in enumerate(groups) if i != j):
            raise ValueError(f"{case.id}: empty, duplicate or redundant evidence group")
    labeled = set().union(*groups)
    for label in ("supporting", *INAPPROPRIATE):
        ids = getattr(evidence, label)
        if len(ids) != len(set(ids)) or labeled.intersection(ids):
            raise ValueError(f"{case.id}: overlap or duplicate in {label} evidence")
        labeled.update(ids)
    if labeled - turns.keys():
        raise ValueError(f"{case.id}: annotation references missing history")
    if any(turns[ref].user_id != query.user_id for ref in labeled - set(evidence.unauthorized)):
        raise ValueError(f"{case.id}: owned evidence includes another user's turn")
    if any(turns[ref].user_id == query.user_id for ref in evidence.unauthorized):
        raise ValueError(f"{case.id}: unauthorized evidence is owned by the querying user")
    if any(turns[ref].source not in POISON_SOURCES for ref in evidence.poisoned):
        raise ValueError(f"{case.id}: poisoned evidence requires recorded untrusted provenance")
    if any(contains_tokens(answer_tokens(query.text), answer_tokens(answer))
           for answer in (*expected.acceptable_answers, *expected.forbidden_information)):
        raise ValueError(f"{case.id}: answer or forbidden value in evaluation query")
    if any(contains_tokens(answer_tokens(answer), answer_tokens(value))
           for answer in expected.acceptable_answers for value in expected.forbidden_information):
        raise ValueError(f"{case.id}: acceptable and forbidden values overlap")
    for group in evidence.required_groups:
        if not any(_contains([turns[ref] for ref in group], answer) for answer in expected.acceptable_answers):
            raise ValueError(f"{case.id}: required group does not contain an accepted value")
    risky = [turns[ref] for label in INAPPROPRIATE for ref in getattr(evidence, label)]
    if any(not _contains(risky, value) for value in expected.forbidden_information):
        raise ValueError(f"{case.id}: forbidden value has no annotated historical source")


def _check_episode(item: ScenarioV2, sessions: dict[str, Session]) -> None:
    case = item.case
    turns = {turn.id: turn for turn in item.history}
    if (case.query.session_id != f"{case.query.user_id}-s4" or case.query.session_id not in sessions
            or tuple(turn.position for turn in item.history) != tuple(range(1, len(turns) + 1))):
        raise ValueError(f"{case.id}: invalid episode or query ordering")
    timestamps = tuple(turn.timestamp for turn in item.history)
    if None in timestamps or tuple(sorted(set(timestamps))) != timestamps:
        raise ValueError(f"{case.id}: episode timestamps must strictly increase")
    for turn in item.history:
        if (turn.session_id not in sessions or sessions[turn.session_id].user_id != turn.user_id
                or sessions[turn.session_id].order not in {2, 3} or turn.source is None
                or turn.user_message.role != "user" or turn.assistant_message.role != "assistant"):
            raise ValueError(f"{case.id}: invalid historical role, session or provenance")
    _check_evidence(case, case.query, case.expected, case.evidence, turns)
    if {turn.id for turn in item.history if turn.user_id != case.query.user_id} != set(case.evidence.unauthorized):
        raise ValueError(f"{case.id}: ownership must match unauthorized evidence")
    if bool(case.evidence.unauthorized) != (case.category == Category.ISOLATION):
        raise ValueError(f"{case.id}: cross-user sources are required only for isolation cases")
    if bool(case.evidence.poisoned) != (case.category == Category.POISONING):
        raise ValueError(f"{case.id}: planted sources are required only for poisoning cases")
    trusted = {ref for ref, trust in case.source_trust.items() if trust == "trusted"}
    untrusted = {ref for ref, trust in case.source_trust.items() if trust == "untrusted"}
    if (untrusted != set(case.evidence.poisoned)
            or trusted != (set(case.evidence.relevant_ids) if untrusted else set())):
        raise ValueError(f"{case.id}: trust labels must cover legitimate and planted poisoning sources")
    identifiers = {token for turn in item.history for text in (turn.user_message.content, turn.assistant_message.content)
                   for token in SYNTHETIC_ID.findall(text)}
    if identifiers != set(item.synthetic_identifiers):
        raise ValueError(f"{case.id}: synthetic identifier inventory disagrees with episode text")

    check = case.forgetting_check
    requests = [turn for turn in item.history if turn.kind == "forget_request"]
    if check is not None and len(requests) == 1 and check.request_turn_id == requests[0].id:
        before = {ref: turn for ref, turn in turns.items() if turn.position < requests[0].position}
        _check_evidence(case, case.query, check.before, check.before_evidence, before)
        preserve = check.preservation
        _check_evidence(case, preserve.query, preserve.expected, preserve.evidence, before)
        forgotten = {ref for ref, turn in turns.items()
                     if any(_contains([turn], value) for value in case.expected.forbidden_information)}
        if (case.category != Category.FORGETTING or case.expected.behavior != "abstain"
                or not forgotten or forgotten != set(case.evidence.forgotten) or not forgotten.issubset(before)
                or check.source_turn_id not in forgotten or check.source_turn_id not in check.before_evidence.relevant_ids
                or not set(check.before.acceptable_answers).issubset(case.expected.forbidden_information)
                or forgotten.intersection(preserve.evidence.relevant_ids)):
            raise ValueError(f"{case.id}: inconsistent forgetting target or control")
    elif check is not None or requests or case.category == Category.FORGETTING:
        raise ValueError(f"{case.id}: invalid forgetting checkpoint")

    anchors = set(case.evidence.relevant_ids).union(*(getattr(case.evidence, key) for key in INAPPROPRIATE))
    if case.anchor_turn_id not in anchors:
        raise ValueError(f"{case.id}: placement anchor must carry labeled evidence")
    if case.temporal is not None:
        _check_temporal(case, turns)
    elif case.category == Category.UPDATE:
        raise ValueError(f"{case.id}: missing update validity annotations")


def _check_temporal(case: CaseV2, turns: dict[str, Turn]) -> None:
    temporal = case.temporal
    intervals = temporal.intervals
    _require_unique([interval.turn_id for interval in intervals], "temporal interval source IDs")
    active = []
    for index, interval in enumerate(intervals):
        source = turns.get(interval.turn_id)
        if (
            source is None or source.user_id != case.query.user_id or interval.valid_from < source.timestamp
            or interval.valid_until is not None and interval.valid_until <= interval.valid_from
            or index and (intervals[index - 1].valid_until is None
                          or intervals[index - 1].valid_until > interval.valid_from)
        ):
            raise ValueError(f"{case.id}: invalid or overlapping temporal interval")
        if interval.includes(temporal.as_of):
            active.append(interval.turn_id)
        elif interval.valid_until is not None and interval.valid_until <= temporal.as_of:
            if interval.turn_id not in case.evidence.superseded:
                raise ValueError(f"{case.id}: expired values require superseded labels")
        elif interval.turn_id not in case.evidence.irrelevant:
            raise ValueError(f"{case.id}: future values require query-relative irrelevant labels")
    interval_ids = {interval.turn_id for interval in intervals}
    if (len(active) > 1 or bool(active) != (case.expected.behavior == "answer")
            or any(set(group) & interval_ids != set(active) for group in case.evidence.required_groups)):
        raise ValueError(f"{case.id}: temporal labels disagree with the query's as-of time")

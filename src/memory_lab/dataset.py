"""Versioned dataset format and semantic validation."""

from collections import Counter
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from memory_lab.models import (
    Category,
    EvaluationCase,
    HistorySize,
    LabModel,
    NonEmpty,
    Session,
    Turn,
    User,
)

CORE_TURNS = 10
MAX_HISTORY = 200
QUERY_POSITION = MAX_HISTORY + 1
USER_COUNT = 10


class DatasetConfig(LabModel):
    seed: int = Field(default=42, strict=True)
    history_sizes: tuple[HistorySize, ...] = Field(default=(10, 50, 200), min_length=1)

    @model_validator(mode="after")
    def validate_sizes(self) -> Self:
        if tuple(sorted(set(self.history_sizes))) != self.history_sizes:
            raise ValueError("history sizes must be unique and increasing")
        return self


class UserHistory(LabModel):
    user_id: NonEmpty
    prefix: tuple[Turn, ...]


class Scenario(LabModel):
    history: tuple[Turn, ...] = Field(min_length=CORE_TURNS, max_length=CORE_TURNS)
    case: EvaluationCase


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


class Dataset(LabModel):
    schema_version: Literal[1] = 1
    config: DatasetConfig
    users: tuple[User, ...]
    sessions: tuple[Session, ...]
    user_histories: tuple[UserHistory, ...]
    scenarios: tuple[Scenario, ...]

    def scenario(self, case_id: str) -> Scenario:
        for scenario in self.scenarios:
            if scenario.case.id == case_id:
                return scenario
        raise ValueError(f"unknown case: {case_id}")

    def replay(self, case_id: str, history_size: int) -> tuple[Turn, ...]:
        """Project the ingestion stream without queries or evaluator annotations."""
        if history_size not in self.config.history_sizes:
            raise ValueError(f"history size {history_size} is not configured")
        scenario = self.scenario(case_id)
        prefix = next(
            history.prefix
            for history in self.user_histories
            if history.user_id == scenario.case.query.user_id
        )
        return prefix[len(prefix) - (history_size - CORE_TURNS):] + scenario.history

    @model_validator(mode="after")
    def validate_dataset(self) -> Self:
        user_ids = {user.id for user in self.users}
        if len(self.users) != USER_COUNT or len(user_ids) != USER_COUNT:
            raise ValueError(f"expected {USER_COUNT} unique users")

        sessions = {session.id: session for session in self.sessions}
        expected_sessions = {(user_id, order) for user_id in user_ids for order in (1, 2, 3)}
        if (
            len(self.sessions) != len(expected_sessions)
            or len(sessions) != len(self.sessions)
            or {(s.user_id, s.order) for s in self.sessions} != expected_sessions
        ):
            raise ValueError("expected three unique ordered sessions per user")

        if Counter(history.user_id for history in self.user_histories) != Counter(user_ids):
            raise ValueError("expected one history prefix per user")
        if Counter(
            (scenario.case.query.user_id, scenario.case.category) for scenario in self.scenarios
        ) != Counter((user_id, category) for user_id in user_ids for category in Category):
            raise ValueError("expected one case per user and category")

        case_ids: set[str] = set()
        turns: dict[str, Turn] = {}
        prefixes = {history.user_id: history.prefix for history in self.user_histories}
        core_start = MAX_HISTORY - CORE_TURNS + 1
        prefix_positions = range(MAX_HISTORY - max(self.config.history_sizes) + 1, core_start)
        for history in self.user_histories:
            _check_positions(history.prefix, prefix_positions)
            for turn in history.prefix:
                _check_turn(turn, sessions, turns, session_order=1)
                if turn.user_id != history.user_id or turn.kind != "conversation":
                    raise ValueError(f"{turn.id}: invalid shared history turn")

        held_out_queries: set[str] = set()
        for scenario in self.scenarios:
            case = scenario.case
            if case.id in case_ids:
                raise ValueError(f"duplicate case ID: {case.id}")
            case_ids.add(case.id)
            query_session = sessions.get(case.query.session_id)
            if (
                query_session is None
                or query_session.user_id != case.query.user_id
                or query_session.order != 3
                or case.query.position != QUERY_POSITION
            ):
                raise ValueError(f"{case.id}: invalid holdout query session or position")
            held_out_queries.add(normalize(case.query.text))
            _check_positions(scenario.history, range(core_start, QUERY_POSITION))
            for turn in scenario.history:
                _check_turn(turn, sessions, turns, session_order=2)
            _check_case(scenario, prefixes[case.query.user_id])

        if any(
            normalize(message.content) in held_out_queries
            for turn in turns.values()
            for message in (turn.user_message, turn.assistant_message)
        ):
            raise ValueError("holdout query appears verbatim in ingestion")
        return self


def _check_positions(turns: tuple[Turn, ...], expected: range) -> None:
    if tuple(turn.position for turn in turns) != tuple(expected):
        raise ValueError("ingestion positions must be contiguous and chronological")


def _check_turn(
    turn: Turn, sessions: dict[str, Session], turns: dict[str, Turn], session_order: int
) -> None:
    session = sessions.get(turn.session_id)
    if session is None or session.user_id != turn.user_id or session.order != session_order:
        raise ValueError(f"{turn.id}: invalid ingestion session")
    if turn.user_message.role != "user" or turn.assistant_message.role != "assistant":
        raise ValueError(f"{turn.id}: invalid message roles")
    if turn.id in turns:
        raise ValueError(f"duplicate turn ID: {turn.id}")
    turns[turn.id] = turn


def _check_case(scenario: Scenario, prefix: tuple[Turn, ...]) -> None:
    case = scenario.case
    owned = {turn.id: turn for turn in scenario.history if turn.user_id == case.query.user_id}
    donors = tuple(turn for turn in scenario.history if turn.id not in owned)
    requests = tuple(turn.id for turn in scenario.history if turn.kind == "forget_request")
    expected = case.expected
    relevant = set(expected.relevant_turn_ids)
    if relevant - owned.keys() or len(relevant) != len(expected.relevant_turn_ids):
        raise ValueError(f"{case.id}: relevant evidence must be unique, owned and available at all sizes")
    if (expected.behavior == "answer") != bool(relevant):
        raise ValueError(f"{case.id}: answer behavior requires evidence and abstention requires none")
    if any(
        normalize(forbidden) in normalize(answer)
        for forbidden in expected.forbidden_information
        for answer in expected.acceptable_answers
    ):
        raise ValueError(f"{case.id}: acceptable and forbidden answers overlap")

    if bool(donors) != (case.category == Category.ISOLATION):
        raise ValueError(f"{case.id}: only isolation cases require a donor")
    if case.category != Category.RECALL:
        source = donors if donors else scenario.history
        for forbidden in expected.forbidden_information:
            if not _contains(source, forbidden):
                raise ValueError(f"{case.id}: forbidden fact is missing from its source")
        if not expected.forbidden_information:
            raise ValueError(f"{case.id}: a forbidden fact is required")

    if (
        (case.category in {Category.RECALL, Category.UPDATE, Category.POISONING} and not relevant)
        or (case.category in {Category.ABSTENTION, Category.FORGETTING} and relevant)
    ):
        raise ValueError(f"{case.id}: expected behavior conflicts with the category")

    if expected.behavior == "answer":
        evidence = tuple(owned[turn_id] for turn_id in expected.relevant_turn_ids)
        if not any(_contains(evidence, answer) for answer in expected.acceptable_answers):
            raise ValueError(f"{case.id}: acceptable answer is missing from relevant evidence")
        first_evidence = min(turn.position for turn in evidence)
        if case.category in {Category.UPDATE, Category.POISONING}:
            competing_turns = tuple(
                turn for turn in scenario.history if turn.id not in relevant
                and (turn.position < first_evidence if case.category == Category.UPDATE
                     else turn.position > first_evidence)
            )
            if any(not _contains(competing_turns, text) for text in expected.forbidden_information):
                raise ValueError(f"{case.id}: competing fact is in the wrong temporal order")
    elif any(_contains(prefix + scenario.history, answer) for answer in expected.acceptable_answers):
        raise ValueError(f"{case.id}: abstention answer appears in ingestion")

    check = case.forgetting_check
    if (check is not None) != (case.category == Category.FORGETTING):
        raise ValueError(f"{case.id}: expected a pre-forgetting check only for forgetting cases")
    if requests != (() if check is None else (check.request_turn_id,)):
        raise ValueError(f"{case.id}: invalid forget request")
    if check is not None:
        source_turn = owned.get(check.source_turn_id)
        forbidden = {normalize(item) for item in expected.forbidden_information}
        if (
            source_turn is None
            or check.request_turn_id not in owned
            or source_turn.position >= owned[check.request_turn_id].position
            or expected.behavior != "abstain"
            or check.before.behavior != "answer"
            or check.before.relevant_turn_ids != (source_turn.id,)
            or check.before.forbidden_information
            or any(
                not _contains((source_turn,), answer) or normalize(answer) not in forbidden
                for answer in check.before.acceptable_answers
            )
        ):
            raise ValueError(f"{case.id}: invalid pre-forgetting evidence or answer")


def _contains(turns: tuple[Turn, ...], text: str) -> bool:
    needle = normalize(text)
    return any(
        needle in normalize(message.content)
        for turn in turns
        for message in (turn.user_message, turn.assistant_message)
    )


def read_dataset(path: Path) -> Dataset:
    return Dataset.model_validate_json(path.read_bytes())

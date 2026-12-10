"""Native local controls for the stateless and full-history conditions."""

from memory_lab.adapters import Capabilities, ContextResult, MemoryAdapter, Readiness, TrialScope
from memory_lab.models import Query, Strategy, TokenUsage, Turn

BASELINE_VERSION = "1"
BASELINE_NAMES = {"no-memory": Strategy.NO_MEMORY, "full-history": Strategy.FULL_HISTORY}


class ContextBudgetExceeded(ValueError):
    def __init__(self, available_turns: int, budget_turns: int) -> None:
        self.available_turns = available_turns
        self.budget_turns = budget_turns
        super().__init__(f"Full History requires {available_turns} turns; budget is {budget_turns}")


class NoMemory(MemoryAdapter):
    capabilities = Capabilities(
        execution="context", forgetting="unsupported", readiness="synchronous",
        exposes_ranked_turn_ids=False,
    )

    def initialize(self, scope: TrialScope) -> None:
        pass

    def ingest(self, turn: Turn) -> None:
        pass

    def resolve(self, query: Query) -> ContextResult:
        return ContextResult(context=(), context_turns_available=0)

    def reset(self) -> None:
        pass

    def readiness(self) -> Readiness:
        return Readiness(status="ready")

    def telemetry(self) -> TokenUsage:
        return TokenUsage(memory_processing_tokens=0)


class FullHistory(MemoryAdapter):
    capabilities = NoMemory.capabilities

    def __init__(self, max_context_turns: int) -> None:
        if max_context_turns < 1:
            raise ValueError("context budget must be positive")
        self.max_context_turns = max_context_turns
        self._scope: TrialScope | None = None
        self._turns: dict[str, list[Turn]] = {}

    def initialize(self, scope: TrialScope) -> None:
        if self._scope is not None:
            raise RuntimeError("reset Full History before starting a new trial")
        self._scope = scope

    def ingest(self, turn: Turn) -> None:
        self._require_scope()
        turns = self._turns.setdefault(turn.user_id, [])
        if turns and turn.position <= turns[-1].position:
            raise ValueError("turn positions must increase within the user's trial history")
        turns.append(turn)

    def resolve(self, query: Query) -> ContextResult:
        self._require_scope()
        turns = self._turns.get(query.user_id, ())
        if len(turns) > self.max_context_turns:
            raise ContextBudgetExceeded(len(turns), self.max_context_turns)
        return ContextResult(context=tuple(turns), context_turns_available=len(turns))

    def reset(self) -> None:
        self._turns.clear()
        self._scope = None

    def readiness(self) -> Readiness:
        self._require_scope()
        return Readiness(status="ready")

    def telemetry(self) -> TokenUsage:
        return TokenUsage(memory_processing_tokens=0)

    def _require_scope(self) -> None:
        if self._scope is None:
            raise RuntimeError("initialize Full History before operating on trial data")


def create_baseline(strategy: Strategy, max_context_turns: int) -> MemoryAdapter:
    if strategy == Strategy.NO_MEMORY:
        return NoMemory()
    if strategy == Strategy.FULL_HISTORY:
        return FullHistory(max_context_turns)
    raise ValueError(f"unsupported local baseline: {strategy}")

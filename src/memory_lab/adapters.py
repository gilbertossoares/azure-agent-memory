"""Strategy boundary for local retrieval and managed agent execution."""

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import AwareDatetime, NonNegativeFloat, NonNegativeInt, PositiveInt

from memory_lab.embeddings import EmbeddingInfo
from memory_lab.models import ForgetStatus, HistorySize, LabModel, NonEmpty, Query, Strategy, TokenUsage, Turn


class Capabilities(LabModel):
    execution: Literal["context", "managed_answer"]
    forgetting: Literal["unsupported", "request_only", "targeted_delete"]
    readiness: Literal["synchronous", "observable_async", "opaque"]
    exposes_ranked_turn_ids: bool


class TrialScope(LabModel):
    # The runner must mint a new namespace for every trial, retry and probe branch.
    namespace: NonEmpty
    run_id: NonEmpty
    strategy: Strategy
    history_size: HistorySize
    policy_mode: Literal["native", "application"]
    policy_ids: tuple[NonEmpty, ...] = ()


class MemoryExcerpt(LabModel):
    text: NonEmpty
    source_turn_ids: tuple[NonEmpty, ...] | None = None


class RankedEvidence(LabModel):
    rank: PositiveInt
    turn_id: NonEmpty
    user_id: NonEmpty
    session_id: NonEmpty
    position: PositiveInt
    similarity_score: float
    source: Literal["historical_turn"] = "historical_turn"
    timestamp: AwareDatetime | None = None


class VectorSearch(LabModel):
    embedding: EmbeddingInfo
    index_type: NonEmpty
    top_k_requested: PositiveInt
    top_k_returned: NonNegativeInt
    indexed_turns: NonNegativeInt
    indexed_turns_in_trial: NonNegativeInt
    embedding_ms: NonNegativeFloat | None
    indexing_ms: NonNegativeFloat | None
    query_embedding_ms: NonNegativeFloat | None
    search_ms: NonNegativeFloat | None
    context_construction_ms: NonNegativeFloat
    namespace: NonEmpty
    ranked_evidence: tuple[RankedEvidence, ...]
    context_order: Literal["chronological"]
    excluded_turn_ids: tuple[NonEmpty, ...]


class ContextResult(LabModel):
    context: tuple[Turn | MemoryExcerpt, ...]
    ranked_turn_ids: tuple[NonEmpty, ...] | None = None
    context_turns_available: NonNegativeInt | None = None
    vector_search: VectorSearch | None = None


class ManagedAnswer(LabModel):
    answer: str
    ranked_turn_ids: tuple[NonEmpty, ...] | None = None


class ForgetReceipt(LabModel):
    """Record operation status and, when independently verified, deletion evidence."""

    status: ForgetStatus
    storage_deletion_evidence: NonEmpty | None = None


class Readiness(LabModel):
    status: Literal["ready", "pending", "unobservable", "failed"]
    latency_ms: NonNegativeFloat | None = None


class MemoryAdapter(ABC):
    @property
    @abstractmethod
    def capabilities(self) -> Capabilities:
        """Describe supported operations and visibility."""

    @abstractmethod
    def initialize(self, scope: TrialScope) -> None:
        """Bind fresh state to the trial namespace."""

    @abstractmethod
    def ingest(self, turn: Turn) -> None:
        """Accept one historical turn under its recorded user and session."""

    def ingest_batch(self, turns: list[Turn]) -> None:
        """Accept a chronological batch between memory operation boundaries."""
        for turn in turns:
            self.ingest(turn)

    @abstractmethod
    def resolve(self, query: Query) -> ContextResult | ManagedAnswer:
        """Return generation context or execute the managed agent."""

    def forget(self, request: Turn) -> ForgetReceipt:
        """Handle a forget-request turn through the strategy's explicit path."""
        return ForgetReceipt(status="unsupported")

    @abstractmethod
    def reset(self) -> None:
        """Release state owned by this scope. Repeated calls must be safe."""

    def readiness(self) -> Readiness:
        """Return the current state after the latest ingestion or forget operation."""
        return Readiness(status="unobservable")

    def telemetry(self) -> TokenUsage:
        """Return cumulative adapter token usage for the current trial."""
        return TokenUsage()

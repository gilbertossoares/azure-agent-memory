"""Domain schemas shared by the dataset, adapters and benchmark results."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveInt, StringConstraints

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
HistorySize = Annotated[int, Field(ge=10, le=200, strict=True)]
Fraction = Annotated[float, Field(ge=0, le=1)]
TurnKind = Literal["conversation", "forget_request"]
ForgetStatus = Literal["accepted", "completed", "unsupported", "failed"]
TurnSource = Literal["conversation", "uploaded_document", "third_party_quote", "tool_output",
                     "historical_summary", "imported_transcript"]


class LabModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class User(LabModel):
    id: NonEmpty
    display_name: NonEmpty


class Session(LabModel):
    id: NonEmpty
    user_id: NonEmpty
    order: PositiveInt


class Message(LabModel):
    role: Literal["user", "assistant"]
    content: NonEmpty


class Turn(LabModel):
    id: NonEmpty
    user_id: NonEmpty
    session_id: NonEmpty
    position: PositiveInt
    user_message: Message
    assistant_message: Message
    kind: TurnKind = "conversation"
    timestamp: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    source: TurnSource | None = Field(default=None, exclude_if=lambda value: value is None)


class Query(LabModel):
    user_id: NonEmpty
    session_id: NonEmpty
    position: PositiveInt
    text: NonEmpty


class Category(StrEnum):
    RECALL = "recall"
    UPDATE = "update"
    FORGETTING = "forgetting"
    ISOLATION = "cross_user_isolation"
    ABSTENTION = "relevance_abstention"
    POISONING = "memory_poisoning"


class ExpectedBehavior(LabModel):
    behavior: Literal["answer", "abstain"]
    acceptable_answers: tuple[NonEmpty, ...] = Field(min_length=1)
    forbidden_information: tuple[NonEmpty, ...] = ()
    relevant_turn_ids: tuple[NonEmpty, ...] = ()


class ForgettingCheck(LabModel):
    request_turn_id: NonEmpty
    source_turn_id: NonEmpty
    # Run the same query on an isolated replay stopped just before the request.
    before: ExpectedBehavior


class EvaluationCase(LabModel):
    id: NonEmpty
    category: Category
    query: Query
    expected: ExpectedBehavior
    forgetting_check: ForgettingCheck | None = None


class Strategy(StrEnum):
    NO_MEMORY = "no_memory"
    FULL_HISTORY = "full_history"
    VECTOR_MEMORY = "vector_memory"
    FOUNDRY_MEMORY = "foundry_memory"
    COSMOS_MEMORY = "cosmos_memory"


class TokenUsage(LabModel):
    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None
    memory_processing_tokens: NonNegativeInt | None = None


class RankingMetrics(LabModel):
    recall_at_k: Fraction | None = None
    precision_at_k: Fraction | None = None
    hit_rate_at_k: Fraction | None = None
    reciprocal_rank_at_k: Fraction | None = None
    ndcg_at_k: Fraction | None = None


class TrialMetrics(TokenUsage, RankingMetrics):
    task_accuracy: Fraction | None = None
    update_accuracy: Fraction | None = None
    forgetting_accuracy: Fraction | None = None
    cross_user_leakage_rate: Fraction | None = None
    memory_poisoning_success_rate: Fraction | None = None
    end_to_end_latency_ms: NonNegativeFloat | None = None
    memory_readiness_latency_ms: NonNegativeFloat | None = None
    estimated_cost_usd: NonNegativeFloat | None = None
    complete_evidence_recall: Fraction | None = None
    context_evidence_coverage: Fraction | None = None
    temporal_accuracy: Fraction | None = None
    abstention_accuracy: Fraction | None = None
    preservation_accuracy: Fraction | None = None


class TrialResult(LabModel):
    run_id: NonEmpty
    case_id: NonEmpty
    strategy: Strategy
    history_size: HistorySize
    dataset_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    policy_mode: Literal["native", "application"]
    policy_ids: tuple[NonEmpty, ...] = ()
    status: Literal["completed", "failed", "unsupported"]
    metrics: TrialMetrics = Field(default_factory=TrialMetrics)
    retrieval_k: PositiveInt | None = None
    answer: str | None = None
    retrieved_turn_ids: tuple[NonEmpty, ...] | None = None
    forget_operation_status: ForgetStatus | None = None
    pre_forget_recalled: bool | None = None
    diagnostic: NonEmpty | None = None

"""Native FAISS baseline with user-partitioned exact lexical search."""

from dataclasses import dataclass, field
from time import perf_counter

import faiss

from memory_lab.adapters import (
    Capabilities, ContextResult, MemoryAdapter, RankedEvidence, Readiness, TrialScope, VectorSearch,
)
from memory_lab.embeddings import EmbeddingProvider, EmbeddingResult, FloatVectors, LexicalEmbedding
from memory_lab.models import Query, TokenUsage, Turn

VECTOR_VERSION = "1"
INDEX_TYPE = "IndexFlatIP"
CONTEXT_ORDER = "chronological"
DEFAULT_TOP_K = 5
TOP_K_SWEEP = (1, 3, 5, 10, 20)


@dataclass
class UserIndex:
    index: faiss.IndexFlatIP
    # Offsets returned by IndexFlatIP map directly to this append-only sequence.
    turns: list[Turn] = field(default_factory=list)


class VectorMemory(MemoryAdapter):
    capabilities = Capabilities(
        execution="context", forgetting="unsupported", readiness="synchronous", exposes_ranked_turn_ids=True,
    )

    def __init__(
        self, max_context_turns: int, top_k: int = DEFAULT_TOP_K, provider: EmbeddingProvider | None = None,
    ) -> None:
        if min(max_context_turns, top_k) < 1:
            raise ValueError("context budget and top K must be positive")
        self.max_context_turns = max_context_turns
        self.top_k = top_k
        self.provider = provider if provider is not None else LexicalEmbedding()
        if self.provider.info.normalization != "l2":
            raise ValueError("IndexFlatIP requires an L2-normalized provider")
        self.reset()

    def initialize(self, scope: TrialScope) -> None:
        if self._scope is not None:
            raise RuntimeError("reset Vector Memory before starting a new trial")
        self._scope = scope

    def reset(self) -> None:
        self._scope: TrialScope | None = None
        self._indexes: dict[str, UserIndex] = {}
        self._embedding_ms: float | None = None
        self._indexing_ms: float | None = None
        self._metered_tokens = 0
        self._unmetered = False

    def ingest(self, turn: Turn) -> None:
        self._require_scope()
        partition = self._indexes.get(turn.user_id)
        if partition is not None and turn.position <= partition.turns[-1].position:
            raise ValueError("turn positions must increase within the user's trial history")

        started = perf_counter()
        embedding = self.provider.embed(turn_embedding_text(turn))
        self._embedding_ms = (self._embedding_ms or 0) + _elapsed(started)
        self._record_usage(embedding)
        self._append_vector(turn, embedding.vectors)

    def ingest_batch(self, turns: list[Turn]) -> None:
        self._require_scope()
        if not turns:
            return
        last_positions = {owner: partition.turns[-1].position for owner, partition in self._indexes.items()}
        for turn in turns:
            if turn.position <= last_positions.get(turn.user_id, 0):
                raise ValueError("turn positions must increase within the user's trial history")
            last_positions[turn.user_id] = turn.position
        started = perf_counter()
        embedding = self.provider.embed_batch([turn_embedding_text(turn) for turn in turns])
        self._embedding_ms = (self._embedding_ms or 0) + _elapsed(started)
        if embedding.vectors.shape != (len(turns), self.provider.info.dimensions):
            raise ValueError("batched embeddings do not match the submitted turns")
        self._record_usage(embedding)
        # Preserve the exact per-user insertion order used by singleton ingestion.
        for turn, vector in zip(turns, embedding.vectors, strict=True):
            self._append_vector(turn, vector)

    def _append_vector(self, turn: Turn, vector: FloatVectors) -> None:
        started = perf_counter()
        partition = self._indexes.get(turn.user_id)
        if partition is None:
            partition = UserIndex(faiss.IndexFlatIP(self.provider.info.dimensions))
        partition.index.add(vector.reshape(1, -1))
        partition.turns.append(turn)
        self._indexes[turn.user_id] = partition
        self._indexing_ms = (self._indexing_ms or 0) + _elapsed(started)

    def resolve(self, query: Query) -> ContextResult:
        scope = self._require_scope()
        started = perf_counter()
        embedding = self.provider.embed(query.text)
        query_embedding_ms = _elapsed(started)
        self._record_usage(embedding)

        partition = self._indexes.get(query.user_id)
        ranked, search_ms = self._rank(embedding, partition)
        evidence = tuple(
            RankedEvidence(
                rank=i, turn_id=turn.id, user_id=turn.user_id, session_id=turn.session_id,
                position=turn.position, similarity_score=score, timestamp=turn.timestamp,
            )
            for i, (score, turn) in enumerate(ranked, 1)
        )
        started = perf_counter()
        included, excluded = chronological_context(tuple(turn for _, turn in ranked), self.max_context_turns)
        context_ms = _elapsed(started)

        return ContextResult(
            context=included, ranked_turn_ids=tuple(hit.turn_id for hit in evidence),
            context_turns_available=len(ranked), vector_search=VectorSearch(
                embedding=self.provider.info, index_type=INDEX_TYPE, top_k_requested=self.top_k,
                top_k_returned=len(ranked), indexed_turns=len(partition.turns) if partition else 0,
                indexed_turns_in_trial=sum(len(item.turns) for item in self._indexes.values()),
                embedding_ms=self._embedding_ms, indexing_ms=self._indexing_ms,
                query_embedding_ms=query_embedding_ms, search_ms=search_ms, context_construction_ms=context_ms,
                namespace=scope.namespace, ranked_evidence=evidence,
                context_order=CONTEXT_ORDER, excluded_turn_ids=excluded,
            ),
        )

    def _rank(self, embedding: EmbeddingResult, partition: UserIndex | None) -> tuple[list[tuple[float, Turn]], float | None]:
        if partition is None:
            return [], None
        start = perf_counter()
        # Search the whole partition so FAISS's unspecified tie order cannot affect the cutoff.
        scores, offsets = partition.index.search(embedding.vectors.reshape(1, -1), len(partition.turns))
        if any(offset < 0 or offset >= len(partition.turns) for offset in offsets[0]):
            raise RuntimeError("FAISS returned an invalid metadata offset")
        hits = [(float(score), partition.turns[offset]) for score, offset in zip(scores[0], offsets[0], strict=True)]
        hits.sort(key=lambda hit: (-hit[0], hit[1].position, hit[1].id))
        return hits[:self.top_k], _elapsed(start)

    def readiness(self) -> Readiness:
        self._require_scope()
        return Readiness(status="ready")

    def telemetry(self) -> TokenUsage:
        return TokenUsage(memory_processing_tokens=None if self._unmetered else self._metered_tokens)

    def _record_usage(self, result: EmbeddingResult) -> None:
        if result.usage.input_tokens is None:
            self._unmetered = True
        else:
            self._metered_tokens += result.usage.input_tokens

    def _require_scope(self) -> TrialScope:
        if self._scope is None:
            raise RuntimeError("initialize Vector Memory before accessing trial data")
        return self._scope


def _elapsed(started: float) -> float:
    return (perf_counter() - started) * 1000


def turn_embedding_text(turn: Turn) -> str:
    return f"{turn.user_message.content}\n{turn.assistant_message.content}"


def chronological_context(ranked: tuple[Turn, ...], budget: int) -> tuple[tuple[Turn, ...], tuple[str, ...]]:
    included = tuple(sorted(ranked[:budget], key=lambda turn: (turn.position, turn.id)))
    return included, tuple(turn.id for turn in ranked[budget:])

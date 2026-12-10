"""Embedding provider contract and deterministic local lexical implementation."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b
from typing import Literal, Protocol
from unicodedata import normalize

import numpy as np
from numpy.typing import NDArray
from pydantic import PositiveInt

from memory_lab.models import LabModel, TokenUsage

DEFAULT_DIMENSIONS = 1024
WORDS = re.compile(r"[^\W_]+")
FloatVectors = NDArray[np.float32]


class EmbeddingInfo(LabModel):
    provider_id: str
    version: str
    dimensions: PositiveInt
    normalization: Literal["l2", "none"]
    provenance: str


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: FloatVectors
    usage: TokenUsage = TokenUsage()


class EmbeddingProvider(Protocol):
    @property
    def info(self) -> EmbeddingInfo: ...

    def embed(self, text: str) -> EmbeddingResult: ...

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingResult: ...


class LexicalEmbedding:
    """Hash NFKC/case-folded unigram and bigram counts into L2 unit vectors."""

    def __init__(self, dimensions: int = DEFAULT_DIMENSIONS, *, normalize_l2: bool = True) -> None:
        self.info = EmbeddingInfo(
            provider_id="local-lexical-blake2b", version="1", dimensions=dimensions,
            normalization="l2" if normalize_l2 else "none", provenance="synthetic_lexical",
        )

    def embed(self, text: str) -> EmbeddingResult:
        return EmbeddingResult(self._vector(text))

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingResult:
        matrix = np.empty((len(texts), self.info.dimensions), dtype=np.float32)
        for i, text in enumerate(texts):
            matrix[i] = self._vector(text)
        return EmbeddingResult(matrix)

    def _vector(self, text: str) -> FloatVectors:
        words = WORDS.findall(normalize("NFKC", text).casefold())
        vector = np.zeros(self.info.dimensions, dtype=np.float32)
        for word in words:
            vector[self._bucket(f"u:{word}")] += 1
        for first, second in zip(words, words[1:]):
            vector[self._bucket(f"b:{first} {second}")] += 1
        if words and self.info.normalization == "l2":
            vector /= np.linalg.norm(vector)
        return vector

    def _bucket(self, feature: str) -> int:
        digest = blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.info.dimensions

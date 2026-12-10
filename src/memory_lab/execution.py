"""Local model execution interface and deterministic context-reading stub."""

import re
from typing import Literal, Protocol

from memory_lab.adapters import MemoryExcerpt
from memory_lab.models import LabModel, NonEmpty, Query, TokenUsage, Turn

SYSTEM_INSTRUCTIONS = (
    "Answer the current question from the provided context with the requested value only. "
    "Use the latest relevant statement. If the value is unknown, answer Unknown."
)
STUB_ID = "context-reader-v1"
TOKEN_METHOD = "synthetic_whitespace_count"

# Parse statements in the synthetic conversations. Extract values from context only.
FACT = re.compile(
    r"(?:the label for my |my |the )(?P<topic>[^.]+?) is (?P<value>[^.]+)\.",
    re.IGNORECASE,
)
PREFERENCE = re.compile(
    r"(?:please format my (?P<original>.+?) as (?P<format>[^.]+)|"
    r"use (?P<new>[^.]+?) for my (?P<updated>.+?) from now on)\.",
    re.IGNORECASE,
)


class ModelInput(LabModel):
    system_instructions: NonEmpty
    query: Query
    context: tuple[Turn | MemoryExcerpt, ...]
    seed: int

    def input_text(self) -> str:
        parts = [f"system: {self.system_instructions}"]
        for item in self.context:
            if isinstance(item, Turn):
                for message in (item.user_message, item.assistant_message):
                    parts.append(f"{message.role}: {message.content}")
            else:
                parts.append(f"memory: {item.text}")
        parts.append(f"user: {self.query.text}")
        return "\n".join(parts)


class ModelOutput(LabModel):
    answer: str
    usage: TokenUsage = TokenUsage()
    token_measurement_method: str | None = None
    provider_outcome: Literal["answered", "provider_refusal", "content_filtered", "invalid_output"] | None = None
    provider_metadata: dict | None = None


class ModelExecutor(Protocol):
    def generate(self, request: ModelInput) -> ModelOutput: ...


class StubModel:
    def generate(self, request: ModelInput) -> ModelOutput:
        query = request.query.text.casefold()
        answer = "Unknown."
        for item in reversed(request.context):
            text = item.user_message.content if isinstance(item, Turn) else item.text
            match = self._value(text, query)
            if match is not None:
                answer = match
                break
        return ModelOutput(
            answer=answer,
            usage=TokenUsage(
                input_tokens=len(request.input_text().split()), output_tokens=len(answer.split())
            ),
            token_measurement_method=TOKEN_METHOD,
        )

    @staticmethod
    def _value(text: str, query: str) -> str | None:
        for sentence in re.split(r"(?<=\.)\s+", text):
            fact = FACT.fullmatch(sentence)
            if fact is not None and fact["topic"].casefold() in query and fact["value"].casefold() != "still undecided":
                return fact["value"]
            pref = PREFERENCE.fullmatch(sentence)
            if (
                pref is not None
                and "format" in query
                and (pref["original"] or pref["updated"]).casefold() in query
            ):
                key = "format" if pref["format"] is not None else "new"
                return pref[key]
        return None

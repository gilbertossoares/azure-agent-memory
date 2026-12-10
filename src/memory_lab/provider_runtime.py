"""Run-local metering, pricing, and request scheduling for external providers."""

from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path
from time import perf_counter, sleep
from typing import Annotated, Literal
import re
import tomllib

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, StringConstraints

from memory_lab.models import LabModel, NonEmpty

RequestKind = Literal["generation", "embedding"]
Amount = Annotated[Decimal, Field(ge=0)]


class BudgetExceeded(RuntimeError):
    """A configured ceiling prevented the next request."""


class ProviderFailure(RuntimeError):
    """Sanitized error. Never carry an SDK exception body or credentials."""


class ExecutionLimits(LabModel):
    max_trials: PositiveInt = 18
    max_requests: PositiveInt = 400
    max_generation_tokens: PositiveInt = 4000
    max_embedding_tokens: PositiveInt = 100_000
    max_estimated_cost: Annotated[Decimal, Field(gt=0)] | None = None
    timeout_seconds: PositiveFloat = 30
    max_retries: Annotated[int, Field(ge=0, le=5)] = 1
    concurrency: Literal[1] = 1


class LatencyCheckpoint(LabModel):
    engine_tbt_ms: NonNegativeFloat | None = None
    engine_ttft_ms: NonNegativeFloat | None = None
    engine_ttlt_ms: NonNegativeFloat | None = None
    pre_inference_ms: NonNegativeFloat | None = None
    service_tbt_ms: NonNegativeFloat | None = None
    service_ttft_ms: NonNegativeFloat | None = None
    service_ttlt_ms: NonNegativeFloat | None = None
    user_visible_ttft_ms: NonNegativeFloat | None = None


class Usage(LabModel):
    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None
    total_tokens: NonNegativeInt | None = None
    cached_input_tokens: NonNegativeInt | None = None
    reasoning_tokens: NonNegativeInt | None = None
    latency_checkpoint: LatencyCheckpoint | None = None
    input_details: dict[str, NonNegativeInt] | None = None
    output_details: dict[str, NonNegativeInt] | None = None


class Rates(LabModel):
    deployment: NonEmpty
    model: NonEmpty
    region: str | None = None
    deployment_type: str | None = None
    input_per_million: Amount
    output_per_million: Amount | None = None
    cached_input_per_million: Amount | None = None


class Pricing(LabModel):
    version: Literal[1] = 1
    provider: Literal["azure-openai"]
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
    effective_date: date
    source: NonEmpty
    generation: Rates | None = None
    embedding: Rates | None = None

    def price(self, kind: RequestKind, deployment: str, usage: Usage) -> Decimal | None:
        rate = getattr(self, kind)
        if rate is None or rate.deployment != deployment or usage.input_tokens is None:
            return None
        if kind == "embedding":
            return Decimal(usage.input_tokens) * rate.input_per_million / 1_000_000
        if rate.output_per_million is None or usage.output_tokens is None:
            return None
        cached = usage.cached_input_tokens
        if rate.cached_input_per_million is not None and (cached is None or cached > usage.input_tokens):
            return None
        cost = usage.input_tokens * rate.input_per_million + usage.output_tokens * rate.output_per_million
        if rate.cached_input_per_million is not None:
            cost += cached * (rate.cached_input_per_million - rate.input_per_million)
        return cost / 1_000_000

    def reservation(self, kind: RequestKind, deployment: str, input_size: int, output_size: int) -> Decimal | None:
        rates = getattr(self, kind)
        if rates is None or rates.deployment != deployment or (kind == "generation" and rates.output_per_million is None):
            return None
        input_rate = max(rates.input_per_million, rates.cached_input_per_million or Decimal(0))
        return (input_size * input_rate + output_size * (rates.output_per_million or Decimal(0))) / 1_000_000


def read_pricing(path: Path | None) -> Pricing | None:
    return Pricing.model_validate(tomllib.loads(path.read_text())) if path else None


class Attempt(LabModel):
    kind: RequestKind
    deployment: str
    retry_index: int
    latency_ms: float
    http_status: int | None = None
    outcome: Literal["success", "filtered", "error"]
    error: str | None = None
    azure_error_code: str | None = None
    azure_error_message: str | None = None
    parameter: str | None = None
    inner_error_code: str | None = None
    request_id: str | None = None
    response_id: str | None = None
    returned_model: str | None = None
    batch_size: int | None = None
    usage: Usage = Usage()
    estimated_cost: Decimal | None = None


def _value(obj, key: str):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _details(detail) -> dict[str, int] | None:
    if hasattr(detail, "model_dump"):
        detail = detail.model_dump()
    if not isinstance(detail, dict):
        return None
    return {k: v for k, v in detail.items() if isinstance(v, int) and not isinstance(v, bool) and v >= 0} or None


def parse_usage(usage) -> Usage:
    input_details = _details(_value(usage, "prompt_tokens_details"))
    output_details = _details(_value(usage, "completion_tokens_details"))
    checkpoint = _value(usage, "latency_checkpoint")
    timings = {}
    for name in LatencyCheckpoint.model_fields:
        value = _value(checkpoint, name)
        if type(value) in (int, float) and 0 <= value <= 1e15:
            timings[name] = value
    return Usage(
        input_tokens=_value(usage, "prompt_tokens"), output_tokens=_value(usage, "completion_tokens"),
        total_tokens=_value(usage, "total_tokens"),
        cached_input_tokens=input_details.get("cached_tokens") if input_details else None,
        reasoning_tokens=output_details.get("reasoning_tokens") if output_details else None,
        latency_checkpoint=LatencyCheckpoint(**timings) if timings else None,
        input_details=input_details, output_details=output_details,
    )


_PARAMETER = (
    r"(?:temperature|top_p|seed|reasoning_effort|max_completion_tokens|max_tokens|store|messages)"
)
_NUMBER = r"-?\d{1,10}(?:\.\d{1,10})?"
# Azure's message may echo the prompt, credentials, or arbitrary request values. Keep only
# recognized diagnostic sentences whose variable parts are known parameter names or numbers.
_SAFE_MESSAGES = (
    re.compile(rf"Unsupported parameter: ['\"]?{_PARAMETER}['\"]?"
               rf"(?: is not supported(?: with this model)?)?\.?", re.IGNORECASE),
    re.compile(rf"Unsupported value: ['\"]?{_PARAMETER}['\"]? does not support {_NUMBER} with this model\."
               rf"(?: Only the default \({_NUMBER}\) value is supported\.)?", re.IGNORECASE),
    re.compile(rf"(?:Invalid value for|Missing required parameter:) ['\"]?{_PARAMETER}['\"]?\.?", re.IGNORECASE),
)


def _identifier(value) -> str | None:
    if (isinstance(value, str) and not value.lower().startswith(("sk-", "bearer", "api-key"))
            and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\[\]-]{0,127}", value)):
        return value
    return None


def _provider_error_details(body: dict) -> dict:
    error = body.get("error", body)
    inner = _value(error, "innererror") or _value(error, "inner_error") or _value(error, "innerError")
    message = _value(error, "message")
    safe_message = None
    if isinstance(message, str) and message.strip():
        text = " ".join(message.split())
        safe_message = (text if len(text) <= 512 and any(p.fullmatch(text) for p in _SAFE_MESSAGES)
                        else "[redacted provider message]")
    return {
        "azure_error_code": _identifier(_value(error, "code")),
        "azure_error_message": safe_message,
        "parameter": _identifier(_value(error, "param") or _value(error, "parameter")),
        "inner_error_code": _identifier(_value(inner, "code")),
    }


def _known_total(values: list[int | Decimal | None]):
    return sum(values) if values and all(value is not None for value in values) else None


class ProviderRuntime:
    def __init__(self, limits: ExecutionLimits, pricing: Pricing | None = None) -> None:
        if limits.max_estimated_cost is not None and pricing is None:
            raise ValueError("estimated monetary budget requires a pricing file")
        self.limits = limits
        self.pricing = pricing
        self.attempts: list[Attempt] = []
        self.generation_reserved = 0
        self.embedding_reserved = 0
        self.cost_reserved = Decimal(0)
        self.logical_embedding_operations = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def checkpoint(self) -> tuple[int, int, int, int]:
        return len(self.attempts), self.logical_embedding_operations, self.cache_hits, self.cache_misses

    def totals(self, checkpoint=(0, 0, 0, 0)) -> dict:
        offset, logical, hits, misses = checkpoint
        attempts = self.attempts[offset:]
        generation = [event for event in attempts if event.kind == "generation"]
        embedding = [event for event in attempts if event.kind == "embedding"]
        fields = {
            "actual_generation_input_tokens": [item.usage.input_tokens for item in generation],
            "actual_generation_output_tokens": [item.usage.output_tokens for item in generation],
            "actual_generation_cached_tokens": [item.usage.cached_input_tokens for item in generation],
            "actual_generation_reasoning_tokens": [item.usage.reasoning_tokens for item in generation],
            "actual_embedding_tokens": [item.usage.input_tokens for item in embedding],
        }
        if self.pricing is not None:
            fields["estimated_actual_spend"] = [item.estimated_cost for item in attempts]
        else:
            fields["estimated_actual_spend"] = [None for _ in attempts]
        observed = {key: _known_total(values) for key, values in fields.items()}
        cache_hits = self.cache_hits - hits
        retries = sum(event.retry_index > 0 for event in attempts)
        if cache_hits and not embedding:
            observed["actual_embedding_tokens"] = 0
        return {
            "provider_requests": len(attempts), "generation_requests": len(generation),
            "embedding_requests": len(embedding), "retried_requests": retries,
            "logical_embedding_operations": self.logical_embedding_operations - logical,
            "cache_hits": cache_hits, "cache_misses": self.cache_misses - misses,
            "estimated_uncached_logical_embedding_tokens": (
                observed["actual_embedding_tokens"] if not cache_hits and not retries else None
            ),
            "estimated_uncached_workload_cost": observed["estimated_actual_spend"] if not cache_hits and not retries else None,
            "returned_models": {
                kind: sorted({event.returned_model for event in attempts if event.kind == kind and event.returned_model})
                for kind in ("generation", "embedding")
            },
            "currency": self.pricing.currency if self.pricing else None,
            **observed,
            "observed_usage_counts": {key: sum(value is not None for value in values) for key, values in fields.items()},
            "provider_latency_ms": sum(event.latency_ms for event in attempts) if attempts else None,
        }

    def _reserve(self, kind: RequestKind, deployment: str, input_size: int, output_size: int) -> Decimal | None:
        if len(self.attempts) >= self.limits.max_requests:
            raise BudgetExceeded("provider request limit reached")
        if kind == "generation" and self.generation_reserved + output_size > self.limits.max_generation_tokens:
            raise BudgetExceeded("generation output token budget reached")
        if kind == "embedding" and self.embedding_reserved + input_size > self.limits.max_embedding_tokens:
            raise BudgetExceeded("estimated embedding token budget reached")
        cost = self.pricing.reservation(kind, deployment, input_size, output_size) if self.pricing else None
        if self.limits.max_estimated_cost is not None:
            if cost is None:
                raise BudgetExceeded("deployment pricing is incomplete for the monetary budget")
            if self.cost_reserved + cost > self.limits.max_estimated_cost:
                raise BudgetExceeded("estimated monetary budget reached")
        if kind == "embedding":
            self.embedding_reserved += input_size
        else:
            self.generation_reserved += output_size
        if cost is not None:
            self.cost_reserved += cost
        return cost

    def call(
        self, kind: RequestKind, deployment: str, send: Callable, *,
        input_size: int, output_size: int = 0, batch_size: int | None = None,
    ):
        from openai import APIConnectionError, APIStatusError, APITimeoutError

        for retry in range(self.limits.max_retries + 1):
            reservation = self._reserve(kind, deployment, input_size, output_size)
            started = perf_counter()
            response = None
            error = None
            status = None
            request_id = None
            error_details = {}
            retryable = False
            delay = 0.25 * 2**retry
            try:
                response = send()
                request_id = getattr(response, "_request_id", None)
                usage = parse_usage(getattr(response, "usage", None))
                outcome = "success"
            except APIStatusError as exc:
                status = exc.status_code
                headers = exc.response.headers
                request_id = next(
                    (value for item in (exc.request_id, headers.get("apim-request-id"), headers.get("x-ms-request-id"))
                     if (value := _identifier(item)) is not None),
                    None,
                )
                body = exc.body if isinstance(exc.body, dict) else {}
                try:
                    payload = exc.response.json()
                except ValueError:
                    payload = {}
                error_details = _provider_error_details(payload if isinstance(payload, dict) and payload else body)
                code = error_details["azure_error_code"]
                usage = parse_usage(_value(payload, "usage") or body.get("usage"))
                outcome = "filtered" if code in {"content_filter", "ResponsibleAIPolicyViolation"} else "error"
                error = f"HTTP {status}"
                retryable = outcome == "error" and status in {408, 429, 500, 502, 503, 504}
                try:
                    server_delay = max(float(exc.response.headers.get("retry-after", "0")),
                                       float(exc.response.headers.get("retry-after-ms", "0")) / 1000)
                    retryable &= server_delay <= 8
                    delay = max(delay, server_delay)
                except ValueError:
                    pass
            except KeyboardInterrupt:
                self.attempts.append(Attempt(
                    kind=kind, deployment=deployment, retry_index=retry, batch_size=batch_size,
                    latency_ms=(perf_counter() - started) * 1000, outcome="error", error="request interrupted",
                ))
                raise
            except (APITimeoutError, APIConnectionError):
                usage = Usage()
                outcome, error, retryable = "error", "provider timeout or connection error", True
            except Exception:
                usage = Usage()
                outcome, error = "error", "provider SDK or authentication error"

            cost = self.pricing.price(kind, deployment, usage) if self.pricing else None
            if reservation is not None and cost is not None:
                self.cost_reserved += cost - reservation
            if kind == "generation" and usage.output_tokens is not None:
                self.generation_reserved += usage.output_tokens - output_size
            if kind == "embedding" and usage.input_tokens is not None:
                self.embedding_reserved += usage.input_tokens - input_size
            attempt = Attempt(
                kind=kind, deployment=deployment, retry_index=retry, latency_ms=(perf_counter() - started) * 1000,
                batch_size=batch_size, request_id=request_id, http_status=status, outcome=outcome, error=error,
                response_id=getattr(response, "id", None), returned_model=getattr(response, "model", None),
                usage=usage, estimated_cost=cost, **error_details,
            )
            self.attempts.append(attempt)
            if outcome != "error":
                return response, attempt
            if not retryable or retry == self.limits.max_retries:
                raise ProviderFailure(f"Azure OpenAI {kind}: {error}") from None
            sleep(delay)
        raise AssertionError("request attempts exhausted without terminal state")

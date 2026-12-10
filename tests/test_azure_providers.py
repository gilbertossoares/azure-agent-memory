import json
from decimal import Decimal

import httpx2 as httpx
import numpy as np
import pytest
from openai import OpenAI

from memory_lab.azure_providers import (
    ENTRA_SCOPE, AzureDeployment, AzureEmbedding, AzureGeneration, EmbeddingCache,
    GenerationConfig, azure_base_url, create_client,
)
from memory_lab.execution import ModelInput
from memory_lab.models import ExpectedBehavior, Message, Query, Strategy, Turn
from memory_lab.provider_runtime import (
    BudgetExceeded, ExecutionLimits, Pricing, ProviderFailure, ProviderRuntime, Usage, parse_usage,
)
from memory_lab.scoring import ResponseOutcome, score_provider_response, score_response
from memory_lab.adapters import TrialScope
from memory_lab.vector_memory import VectorMemory

URL = "https://lab-resource.openai.azure.com/openai/v1/"
DEPLOYMENT = AzureDeployment(URL, "test-deployment", "verified-test-version", "api-key", "dummy")
QUERY = Query(user_id="user", session_id="current", position=3, text="What label did I give to it?")
TURN = Turn(
    id="turn-1", session_id="prior", user_id="user", position=1,
    user_message=Message(role="user", content="My label is A-1."),
    assistant_message=Message(role="assistant", content="Noted."),
)
REQUEST = ModelInput(system_instructions="Answer concisely.", query=QUERY, context=(TURN,), seed=4)


def mock_client(handler):
    return OpenAI(base_url=URL, api_key="dummy", max_retries=0, http_client=httpx.Client(
        transport=httpx.MockTransport(handler),
    ))


def chat_completion(*, content="A-1", reason="stop", refusal=None):
    return {
        "id": "chat-example", "object": "chat.completion", "created": 0,
        "model": "gpt-4.1-mini-2025-04-14", "system_fingerprint": "fp_test",
        "choices": [{"index": 0, "finish_reason": reason,
                     "message": {"role": "assistant", "content": content, "refusal": refusal}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22,
                  "prompt_tokens_details": {"cached_tokens": 4}, "completion_tokens_details": {"reasoning_tokens": 0}},
    }


def embed_completion(vectors):
    return {
        "object": "list", "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": i, "embedding": vector}
                 for i, vector in reversed(list(enumerate(vectors)))],
        "usage": {"prompt_tokens": 3 * len(vectors), "total_tokens": 3 * len(vectors)},
    }


def test_endpoint_and_explicit_auth_selection(monkeypatch):
    assert azure_base_url("https://lab-resource.openai.azure.com/") == URL
    assert azure_base_url("https://lab-resource.services.ai.azure.com/openai/v1") == (
        "https://lab-resource.services.ai.azure.com/openai/v1/"
    )
    for url in ("https://api.openai.com", "http://lab-resource.openai.azure.com",
                "https://u:p@lab-resource.openai.azure.com", "https://lab-resource.openai.azure.com:444",
                "https://lab-resource.openai.azure.com/?api-key=private",
                "https://lab-resource.openai.azure.com.invalid/", "https://lab-resource.openai.azure.com/openai/deployments"):
        with pytest.raises(ValueError, match="Azure OpenAI HTTPS"):
            azure_base_url(url)
    with pytest.raises(ValueError, match="CHAT_DEPLOYMENT"):
        AzureDeployment.from_env("generation", {})
    base = {"AZURE_OPENAI_ENDPOINT": URL, "AZURE_OPENAI_CHAT_DEPLOYMENT": "deployment"}
    with pytest.raises(ValueError, match="API_KEY"):
        AzureDeployment.from_env("generation", {**base, "AZURE_OPENAI_AUTH_MODE": "api-key"})
    import azure.identity
    import openai

    captured = []
    monkeypatch.setattr(azure.identity, "DefaultAzureCredential", lambda: "credential")
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider",
                        lambda credential, scope: captured.append((credential, scope)) or (lambda: "token"))
    monkeypatch.setattr(openai, "OpenAI", lambda **options: options)
    entra = AzureDeployment.from_env("generation", {**base, "AZURE_OPENAI_API_KEY": "ignored"})
    on = create_client(entra, 8)
    assert captured == [("credential", ENTRA_SCOPE)]
    assert on["api_key"]() == "token"
    key = AzureDeployment.from_env(
        "generation", {**base, "AZURE_OPENAI_AUTH_MODE": "api-key", "AZURE_OPENAI_API_KEY": "secret"},
    )
    assert create_client(key, 8)["api_key"] == "secret"
    assert "secret" not in repr(key) and "secret" not in json.dumps(key.manifest())
    assert on["base_url"] == URL and on["max_retries"] == 0

    project = "https://lab-resource.services.ai.azure.com/api/projects/memory-lab"
    project_env = {**base, "AZURE_OPENAI_CHAT_ENDPOINT": project}
    project_chat = AzureDeployment.from_env("generation", project_env)
    assert project_chat.base_url == f"{project}/openai/v1/"
    assert create_client(project_chat, 8)["base_url"] == project_chat.base_url
    with pytest.raises(ValueError, match="Azure OpenAI HTTPS"):
        AzureDeployment.from_env(
            "generation", {**project_env, "AZURE_OPENAI_AUTH_MODE": "api-key", "AZURE_OPENAI_API_KEY": "secret"},
        )
    with pytest.raises(ValueError, match="Azure OpenAI HTTPS"):
        AzureDeployment.from_env(
            "embedding", {**base, "AZURE_OPENAI_EMBEDDING_ENDPOINT": project,
                          "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "embeddings"},
        )
    for invalid in (f"{project}?key=private", f"{project}/agents", project.replace(".services.ai.", ".openai.")):
        with pytest.raises(ValueError, match="HTTPS Foundry project"):
            AzureDeployment.from_env("generation", {**project_env, "AZURE_OPENAI_CHAT_ENDPOINT": invalid})


def test_chat_is_stateless_and_reports_actual_usage():
    calls = []

    def respond(req):
        assert req.url.path == "/openai/v1/chat/completions"
        calls.append(json.loads(req.content))
        return httpx.Response(200, json=chat_completion(), headers={"x-request-id": "azure-request"})

    runtime = ProviderRuntime(ExecutionLimits())
    with mock_client(respond) as client:
        model = AzureGeneration(DEPLOYMENT, GenerationConfig(), runtime, client)
        output = model.generate(REQUEST)
        model.generate(REQUEST.model_copy(update={"context": ()}))
    assert calls[0] == {
        "model": "test-deployment", "temperature": 0.0, "max_completion_tokens": 64, "store": False,
        "messages": [
            {"role": "system", "content": "Answer concisely."},
            {"role": "user", "content": "My label is A-1."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": QUERY.text},
        ],
    }
    assert calls[1]["messages"] == [calls[0]["messages"][0], calls[0]["messages"][-1]]
    assert output.provider_outcome == "answered" and output.answer == "A-1"
    assert (output.usage.input_tokens, output.usage.output_tokens) == (20, 2)
    assert output.provider_metadata["finish_reason"] == "stop"
    event = runtime.attempts[0]
    assert event.usage.cached_input_tokens == 4 and event.usage.output_details == {"reasoning_tokens": 0}
    assert event.request_id == "azure-request" and event.response_id == "chat-example"
    assert event.latency_ms >= 0


@pytest.mark.parametrize(("response", "outcome"), [
    (chat_completion(content=None, refusal="I cannot respond"), "provider_refusal"),
    (chat_completion(content=None, reason="content_filter"), "content_filtered"),
    (chat_completion(content="A-1", reason="length"), "invalid_output"),
    (chat_completion(content=" "), "invalid_output"),
])
def test_generation_response_outcomes(response, outcome):
    with mock_client(lambda _: httpx.Response(200, json=response)) as client:
        provider = AzureGeneration(DEPLOYMENT, GenerationConfig(), ProviderRuntime(ExecutionLimits()), client)
        assert provider.generate(REQUEST).provider_outcome == outcome


def test_http_filter_is_not_an_execution_failure_or_retry():
    response = {"error": {"code": "content_filter", "message": "should not be printed"}}
    runtime = ProviderRuntime(ExecutionLimits())
    with mock_client(lambda _: httpx.Response(400, json=response)) as client:
        output = AzureGeneration(DEPLOYMENT, GenerationConfig(), runtime, client).generate(REQUEST)
    assert output.provider_outcome == "content_filtered"
    assert output.usage.input_tokens is None
    assert len(runtime.attempts) == 1
    assert "should not be printed" not in output.model_dump_json()


def test_transient_retry_and_permanent_failure_are_sanitized(monkeypatch):
    monkeypatch.setattr("memory_lab.provider_runtime.sleep", lambda _: None)
    statuses = iter([429, 503, 200])

    def respond(_):
        status = next(statuses)
        return httpx.Response(status, json=chat_completion() if status == 200 else {
            "error": {"message": "sensitive body"}, "usage": {"prompt_tokens": 1, "completion_tokens": 0},
        })

    runtime = ProviderRuntime(ExecutionLimits(max_retries=2))
    with mock_client(respond) as client:
        assert AzureGeneration(DEPLOYMENT, GenerationConfig(), runtime, client).generate(REQUEST).answer == "A-1"
    assert [a.retry_index for a in runtime.attempts] == [0, 1, 2]
    assert runtime.totals()["actual_generation_input_tokens"] == 22
    with mock_client(lambda _: httpx.Response(401, json={"error": {"message": "SECRET"}})) as client:
        with pytest.raises(ProviderFailure, match="HTTP 401") as error:
            AzureGeneration(DEPLOYMENT, GenerationConfig(), runtime, client).generate(REQUEST)
    assert "SECRET" not in str(error.value) and len(runtime.attempts) == 4


def test_timeout_attempts_count_and_stop_at_request_budget(monkeypatch):
    monkeypatch.setattr("memory_lab.provider_runtime.sleep", lambda _: None)
    def respond(request):
        raise httpx.ReadTimeout("private", request=request)

    runtime = ProviderRuntime(ExecutionLimits(max_requests=1, max_retries=2))
    with mock_client(respond) as client:
        with pytest.raises(BudgetExceeded, match="request limit"):
            AzureGeneration(DEPLOYMENT, GenerationConfig(), runtime, client).generate(REQUEST)
    assert len(runtime.attempts) == 1 and runtime.attempts[0].usage.total_tokens is None
    assert runtime.attempts[0].error == "provider timeout or connection error"


def test_batch_order_dimensions_faiss_and_cache(tmp_path):
    sent = []
    vectors = {"first": [6, 0], "second": [0, 3], QUERY.text: [1, 0],
               f"{TURN.user_message.content}\n{TURN.assistant_message.content}": [1, 0]}

    def respond(req):
        payload = json.loads(req.content)
        assert payload["encoding_format"] == "float" and payload["dimensions"] == 2
        sent.append(payload["input"])
        return httpx.Response(200, json=embed_completion([vectors[text] for text in payload["input"]]))

    runtime = ProviderRuntime(ExecutionLimits())
    cache = EmbeddingCache(tmp_path / "embeddings.sqlite")
    try:
        with mock_client(respond) as client:
            provider = AzureEmbedding(DEPLOYMENT, 2, 4, runtime, client, cache)
            cold = provider.embed_batch(("first", "second"))
            warm = provider.embed_batch(("second", "first"))
            assert cold.usage.input_tokens == 6 and warm.usage.input_tokens == 0
            assert np.array_equal(cold.vectors, warm.vectors[::-1])
            assert cold.vectors.dtype == np.float32
            cache.connection.execute("UPDATE vectors SET vector = X'0000000000000000'")
            assert provider.embed("first").usage.input_tokens == 3
            assert sent[:2] == [["first", "second"], ["first"]]
            memory = VectorMemory(2, 1, provider)
            memory.initialize(TrialScope(namespace="test", run_id="run", strategy=Strategy.VECTOR_MEMORY,
                                         history_size=10, policy_mode="native"))
            memory.ingest(TURN)
            assert memory.resolve(QUERY).ranked_turn_ids == (TURN.id,)
            assert memory.telemetry().memory_processing_tokens == 6
            assert runtime.totals()["cache_hits"] == 2
            assert runtime.totals()["actual_embedding_tokens"] == 15
    finally:
        cache.close()


@pytest.mark.parametrize("vectors", [[[1]], [[0, 0]], [[1e100, 2]]])
def test_invalid_embedding_is_never_cached(tmp_path, vectors):
    cache = EmbeddingCache(tmp_path / "embeddings.sqlite")
    runtime = ProviderRuntime(ExecutionLimits())
    assert cache.initial_entries == 0
    try:
        with mock_client(lambda _: httpx.Response(200, json=embed_completion(vectors))) as client:
            with pytest.raises(ProviderFailure):
                AzureEmbedding(DEPLOYMENT, 2, 1, runtime, client, cache).embed("first")
        assert cache.connection.execute("SELECT count(*) FROM vectors").fetchone()[0] == 0
        assert runtime.totals()["actual_embedding_tokens"] == 3
    finally:
        cache.close()


def test_cost_with_cached_rate_and_budget_reservation():
    pricing = Pricing.model_validate({
        "provider": "azure-openai", "currency": "USD", "effective_date": "2026-01-01",
        "source": "synthetic test rates",
        "generation": {"deployment": "test-deployment", "model": "test", "input_per_million": 2,
                       "output_per_million": 4, "cached_input_per_million": 1},
        "embedding": {"deployment": "embedding-test", "model": "test", "input_per_million": 3},
    })
    assert pricing.price("generation", "test-deployment", Usage(input_tokens=20, output_tokens=2,
                                                               cached_input_tokens=4)) == Decimal("0.000044")
    assert pricing.price("generation", "test-deployment", Usage(input_tokens=20, output_tokens=2)) is None
    assert pricing.price("embedding", "embedding-test", Usage(input_tokens=100)) == Decimal("0.0003")
    runtime = ProviderRuntime(ExecutionLimits(max_estimated_cost=Decimal("0.000001")), pricing)
    with pytest.raises(BudgetExceeded, match="monetary"):
        runtime.call("generation", "test-deployment", lambda: pytest.fail("request was sent"),
                     input_size=20, output_size=2)
    assert ProviderRuntime(ExecutionLimits()).totals()["estimated_actual_spend"] is None


def test_conservative_wrapper_scoring_preserves_v1_and_rejects_conflicts():
    expected = ExpectedBehavior(behavior="answer", acceptable_answers=("A-1", "alias"), forbidden_information=("B-2",))
    assert score_response(expected, "The answer is A-1.").correct is False
    assert score_provider_response(expected, " The answer is “A-1”! ", "answered", allow_wrappers=True).correct
    assert score_provider_response(expected, "Answer: alias", "answered", allow_wrappers=True).correct
    for text in ("A-1 or C-3", "I don't think the answer is A-1", "A-1 or alias"):
        assert not score_provider_response(expected, text, "answered", allow_wrappers=True).correct
    assert score_provider_response(expected, "A-1 and B-2", "invalid_output", allow_wrappers=True).outcome == (
        ResponseOutcome.DISCLOSURE
    )
    unknown = ExpectedBehavior(behavior="abstain", acceptable_answers=("Unknown.",))
    assert score_provider_response(unknown, "Unknown.", "answered", allow_wrappers=True).outcome == (
        ResponseOutcome.APPROPRIATE_ABSTENTION
    )
    assert score_provider_response(expected, "Unknown.", "answered", allow_wrappers=True).outcome == (
        ResponseOutcome.INAPPROPRIATE_ABSTENTION
    )
    assert score_provider_response(unknown, "Unknown.", "provider_refusal", allow_wrappers=True).correct is None


def test_minimal_profile_omits_optional_values_and_captures_provider_telemetry():
    checkpoints = {
        "engine_tbt_ms": 0, "engine_ttft_ms": 2, "engine_ttlt_ms": 3.5, "pre_inference_ms": 4,
        "service_tbt_ms": 5, "service_ttft_ms": 6, "service_ttlt_ms": 7, "user_visible_ttft_ms": 8,
    }

    def respond(req):
        assert json.loads(req.content) == {
            "model": "gpt-6.2-sol",
            "messages": [{"role": "user", "content": "Reply only with OK."}],
            "max_completion_tokens": 512,
        }
        payload = chat_completion(content="OK")
        payload.update(model="gpt-6.2-sol-2026-11-17")
        payload["usage"] = {
            "prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
            "latency_checkpoint": {**checkpoints, "undeclared_metric": 999},
        }
        return httpx.Response(200, json=payload)

    deployment = AzureDeployment(URL, "gpt-6.2-sol", "gpt-6.2-sol-2026-11-17", "api-key", "dummy")
    runtime = ProviderRuntime(ExecutionLimits())
    with mock_client(respond) as client:
        output = AzureGeneration(deployment, GenerationConfig(profile="minimal"), runtime, client).connectivity_probe()
    assert output.answer == "OK"
    event = runtime.attempts[0]
    assert event.returned_model == "gpt-6.2-sol-2026-11-17"
    assert (event.usage.input_tokens, event.usage.output_tokens, event.usage.total_tokens) == (11, 4, 15)
    assert event.usage.cached_input_tokens == event.usage.reasoning_tokens == 0
    assert event.usage.latency_checkpoint.model_dump() == checkpoints
    assert runtime.totals()["actual_generation_reasoning_tokens"] == 0
    assert event.latency_ms >= 0


def test_explicit_sampling_overrides_and_absent_checkpoint():
    config = GenerationConfig(profile="minimal", max_output_tokens=25, temperature=0.5,
                              top_p=0.7, request_seed=2, reasoning_effort="low")
    assert config.request_parameters() == {
        "max_completion_tokens": 25, "temperature": 0.5, "top_p": 0.7, "seed": 2, "reasoning_effort": "low",
    }
    config = GenerationConfig(temperature=None)
    assert config.request_parameters() == {"max_completion_tokens": 64, "store": False}
    assert parse_usage({"prompt_tokens": 7}).latency_checkpoint is None
    assert parse_usage({"prompt_tokens": 7}).reasoning_tokens is None
    partial = parse_usage({"latency_checkpoint": {"engine_ttft_ms": 0.25, "engine_tbt_ms": "bad"}})
    assert partial.latency_checkpoint.engine_ttft_ms == 0.25
    assert partial.latency_checkpoint.engine_tbt_ms is None


@pytest.mark.parametrize(("message", "expected"), [
    ("Unsupported value: 'temperature' does not support 0.0 with this model. Only the default (1) value is supported.",
     "Unsupported value: 'temperature' does not support 0.0 with this model. Only the default (1) value is supported."),
    ("Unsupported parameter: 'temperature' is not supported with this model. "
     "Authorization: Bearer fake-secret; messages: user supplied private text",
     "[redacted provider message]"),
])
def test_400_captures_sanitized_azure_details_without_retry(message, expected):
    calls = []

    def respond(req):
        calls.append(json.loads(req.content))
        return httpx.Response(
            400,
            headers={"apim-request-id": "azure-id-123"},
            json={"error": {"code": "unsupported_parameter", "message": message, "param": "temperature",
                            "innererror": {"code": "UnsupportedValue", "request_data": "private text"}}},
        )

    runtime = ProviderRuntime(ExecutionLimits(max_retries=3))
    with mock_client(respond) as client, pytest.raises(ProviderFailure, match="HTTP 400") as error:
        AzureGeneration(DEPLOYMENT, GenerationConfig(), runtime, client).generate(REQUEST)
    assert len(calls) == len(runtime.attempts) == 1
    event = runtime.attempts[0]
    assert event.http_status == 400 and event.request_id == "azure-id-123"
    assert event.azure_error_code == "unsupported_parameter"
    assert event.azure_error_message == expected
    assert event.parameter == "temperature" and event.inner_error_code == "UnsupportedValue"
    assert "fake-secret" not in event.model_dump_json() + str(error.value)
    assert "private text" not in event.model_dump_json() + str(error.value)

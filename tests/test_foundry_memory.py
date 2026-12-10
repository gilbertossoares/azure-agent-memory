import io
import json
from email.message import Message
from pathlib import Path
from runpy import run_path
from time import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from memory_lab import foundry_memory
from memory_lab.foundry_memory import FoundryMemoryClient, FoundryMemoryError

ENDPOINT = "https://demo.services.ai.azure.com/api/projects/example"
STORE = "blog-demo"
ROUTE = f"/api/projects/example/memory_stores/{STORE}"
KEY = "demo-secret"
SUBSCRIPTION = "11111111-1111-1111-1111-111111111111"
TENANT = "22222222-2222-2222-2222-222222222222"


def client(handler):
    return FoundryMemoryClient(ENDPOINT, STORE, lambda: KEY, open_request=handler)


def reply(payload, **headers):
    response = io.BytesIO(json.dumps(payload).encode())
    response.headers = Message()
    response.headers["x-request-id"] = "fixture-request"
    for name, value in headers.items():
        response.headers[name.replace("_", "-")] = value
    return response


@pytest.mark.parametrize("deletion_supported", [True, False])
def test_demo_follows_v1_contract_and_only_resets_its_scopes(monkeypatch, capsys, deletion_supported):
    demo = Path(__file__).resolve().parents[1] / "examples" / "foundry_memory_demo.py"
    run_demo = run_path(str(demo))["run_demo"]
    monkeypatch.setattr(foundry_memory, "sleep", lambda _: None)
    memories = {"existing-user": {"content": "Existing data"}}
    updates = {}
    scopes = []
    reset = []
    deleted = []
    requests = []

    def respond(request, *, timeout):
        method = request.get_method()
        url = urlsplit(request.full_url)
        assert url.hostname == "demo.services.ai.azure.com"
        assert parse_qs(url.query) == {"api-version": ["v1"]}
        headers = {k.lower(): v for k, v in request.header_items()}
        assert headers["authorization"] == f"Bearer {KEY}" and "api-key" not in headers
        assert headers["foundry-features"] == "MemoryStores=V1Preview"
        assert 0 < timeout <= 15
        body = json.loads(request.data) if request.data else {}
        path = url.path
        requests.append((method, path))
        if path == ROUTE:
            assert method == "GET"
            return reply({"name": STORE})
        if path == f"{ROUTE}:update_memories":
            assert method == "POST" and body["update_delay"] == 0
            scope = body["scope"]
            assert scope.startswith("memory-blog-")
            text, = body["items"]
            assert text["role"] == "user" and text["type"] == "message"
            value = next(v for v in ("FastAPI", "Flask", "Django") if v in text["content"])
            if scope not in scopes:
                assert "previous_update_id" not in body
                scopes.append(scope)
            else:
                assert value == "FastAPI" and body["previous_update_id"] == "update-1"
            key = f"update-{len(updates) + 1}"
            updates[key] = scope, value
            return reply({"update_id": key, "status": "queued"}, Operation_Location="https://wrong.example/ignored")
        if path.startswith(f"{ROUTE}/updates/"):
            assert method == "GET"
            key = path.rsplit("/", 1)[1]
            scope, value = updates[key]
            memories[scope] = {"memory_id": f"memory-{value}", "scope": scope, "content": f"Prefers {value}."}
            return reply({"update_id": key, "status": "completed", "result": {"usage": {"embedding_tokens": 9}}})
        if path == f"{ROUTE}:search_memories":
            assert method == "POST" and set(body) == {"scope", "options"}
            memory = memories.get(body["scope"])
            return reply({"memories": [{"memory_item": memory}] if memory else []})
        if path == f"{ROUTE}/items:list":
            assert method == "POST" and body == {"scope": scopes[0]}
            return reply({"data": [memories[scopes[0]]], "has_more": False})
        if path == f"{ROUTE}/items/memory-FastAPI":
            assert method == "DELETE" and body == {}
            if not deletion_supported:
                response = reply({"error": {"code": "MethodNotAllowed"}})
                raise HTTPError(request.full_url, 405, "Method Not Allowed", response.headers, response)
            deleted.append(memories.pop(scopes[0])["memory_id"])
            return reply({"memory_id": deleted[-1], "deleted": True})
        assert path == f"{ROUTE}:delete_scope" and method == "POST"
        scope = body["scope"]
        reset.append(scope)
        memories.pop(scope, None)
        return reply({"scope": scope, "deleted": True})

    run_demo(client(respond))
    assert len(set(scopes)) == 2 and reset == scopes
    assert deleted == (["memory-FastAPI"] if deletion_supported else [])
    assert memories == {"existing-user": {"content": "Existing data"}}
    assert requests.count(("POST", f"{ROUTE}:search_memories")) == 4
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records[1]["usage"] == {"embedding_tokens": 9}
    assert records[2]["usage"] is None and records[2]["latency_ms"] >= 0
    observation = next(r for r in records if r["step"] == "observed memory behavior")
    assert observation["initially_retrieved_flask"] and observation["retrieved_fastapi_after_update"]
    assert observation["second_scope_retrieved_its_own_preference"]
    assert not observation["second_scope_retrieved_first_users_values"]
    assert observation["target_item_retrieved_after_delete_step"] is not deletion_supported
    assert observation["item_delete_acknowledged"] is (True if deletion_supported else None)
    assert observation["behavioral_forgetting"] is None


def test_i_o_is_bounded_and_unexpected_scope_is_rejected():
    calls = []

    def respond(request, *, timeout):
        calls.append((request.get_method(), timeout))
        return reply({"update_id": "pending-id", "status": "queued"})

    with pytest.raises(FoundryMemoryError, match="polling deadline"):
        client(respond).update("demo-scope", "example", wait_seconds=0.1, poll_seconds=1)
    assert calls == [("POST", 0.1)]

    def wrong_scope(request, *, timeout):
        return reply({"data": [{"scope": "other-user", "memory_id": "unrelated", "content": "private"}]})

    with pytest.raises(FoundryMemoryError, match="outside the requested scope"):
        client(wrong_scope).list_items("demo-scope").items("demo-scope")


def test_key_configuration_is_rejected_before_http(monkeypatch):
    for key, value in {
        "FOUNDRY_PROJECT_ENDPOINT": ENDPOINT, "FOUNDRY_MEMORY_STORE_NAME": STORE,
        "FOUNDRY_AUTH_MODE": "api-key", "FOUNDRY_API_KEY": KEY,
    }.items():
        monkeypatch.setenv(key, value)
    def unexpected_transport(*args, **kwargs):
        pytest.fail("a Memory Store transport was constructed in API-key mode")

    monkeypatch.setattr(foundry_memory, "build_opener", unexpected_transport)
    with pytest.raises(FoundryMemoryError, match="require Entra OAuth") as failure:
        with FoundryMemoryClient.from_env():
            pytest.fail("entered unsupported auth mode")
    assert KEY not in str(failure.value)


@pytest.mark.parametrize(("status", "code", "message"), [
    (401, "Unauthorized", "Authentication failed"),
    (403, "Forbidden", "Authorization failed.*project permissions"),
    (404, "NotFound", "Resource or route was not found"),
    (400, "UnsupportedApiVersion", "Verify api-version=v1"),
])
def test_provider_errors_have_safe_diagnostics_and_no_retry(status, code, message):
    calls = []
    def forbidden(request, *, timeout):
        calls.append(request)
        response = reply({"error": {"code": code, "message": KEY}})
        raise HTTPError(request.full_url, status, code, response.headers, response)

    with pytest.raises(FoundryMemoryError, match=f"HTTP {status}.*{message}") as failure:
        client(forbidden).get_store()
    assert len(calls) == 1 and KEY not in str(failure.value)
    assert failure.value.status == status and failure.value.code == code


def test_entra_configuration_requests_the_project_token_scope(monkeypatch):
    import azure.identity

    monkeypatch.setenv("FOUNDRY_PROJECT_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("FOUNDRY_MEMORY_STORE_NAME", STORE)
    monkeypatch.setenv("FOUNDRY_AUTH_MODE", "entra")

    class Credential:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_token(self, scope):
            assert scope == "https://ai.azure.com/.default"
            return SimpleNamespace(token=KEY, expires_on=time() + 3600)

    monkeypatch.setattr(azure.identity, "DefaultAzureCredential", Credential)

    def respond(request, *, timeout):
        assert request.get_header("Authorization") == f"Bearer {KEY}"
        return reply({"name": STORE})

    with FoundryMemoryClient.from_env() as memory:
        memory.open_request = respond
        assert memory.get_store().body["name"] == STORE


@pytest.mark.parametrize("token_error", [False, True])
def test_explicit_cli_mode_checks_active_account_and_uses_separate_credentials(monkeypatch, token_error):
    import azure.identity
    from azure.core.exceptions import ClientAuthenticationError

    from memory_lab.azure_providers import AzureDeployment

    for name, value in {
        "FOUNDRY_PROJECT_ENDPOINT": ENDPOINT, "FOUNDRY_MEMORY_STORE_NAME": STORE,
        "FOUNDRY_AUTH_MODE": "azure-cli", "FOUNDRY_AZURE_SUBSCRIPTION_ID": SUBSCRIPTION,
        "FOUNDRY_AZURE_TENANT_ID": TENANT, "FOUNDRY_API_KEY": "unsupported-key",
        "AZURE_OPENAI_AUTH_MODE": "api-key", "AZURE_OPENAI_API_KEY": "generation-only",
        "AZURE_OPENAI_CHAT_ENDPOINT": "https://demo.openai.azure.com", "AZURE_OPENAI_CHAT_DEPLOYMENT": "gpt-6.2-sol",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("AZURE_OPENAI_CHAT_API_KEY", raising=False)
    token_requests = []

    def account_show(command, **kwargs):
        assert command[:3] == ["az", "account", "show"] and kwargs["capture_output"]
        return SimpleNamespace(stdout=json.dumps({
            "tenant_id": TENANT, "subscription_id": SUBSCRIPTION, "state": "Enabled",
        }))

    class CliCredential:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_token(self, scope):
            token_requests.append(scope)
            if token_error:
                raise ClientAuthenticationError(message="private Azure CLI diagnostic")
            return SimpleNamespace(token=KEY, expires_on=time() + 3600)

    def respond(request, *, timeout):
        assert request.get_header("Authorization") == f"Bearer {KEY}"
        assert not request.has_header("Api-key")
        return reply({"name": STORE})

    monkeypatch.setattr(foundry_memory.subprocess, "run", account_show)
    monkeypatch.setattr(azure.identity, "AzureCliCredential", CliCredential)
    monkeypatch.setattr(azure.identity, "DefaultAzureCredential", lambda: pytest.fail("unexpected credential fallback"))
    with FoundryMemoryClient.from_env() as memory:
        assert memory.azure_cli_account == {"tenant_id": TENANT, "subscription_id": SUBSCRIPTION}
        if token_error:
            memory.open_request = lambda *args, **kwargs: pytest.fail("HTTP request after failing to acquire a token")
            with pytest.raises(FoundryMemoryError, match="active Azure CLI session") as failure:
                memory.get_store()
            assert "private Azure CLI diagnostic" not in str(failure.value)
        else:
            memory.open_request = respond
            assert memory.get_store().body["name"] == STORE
            memory.get_store()
    assert token_requests == ["https://ai.azure.com/.default"]
    assert AzureDeployment.from_env("generation").api_key == "generation-only"
    for field, expected, wrong in (("tenant", TENANT, SUBSCRIPTION), ("subscription", SUBSCRIPTION, TENANT)):
        variable = f"FOUNDRY_AZURE_{field.upper()}_ID"
        monkeypatch.setenv(variable, wrong)
        with pytest.raises(FoundryMemoryError, match=f"active Azure CLI {field} differs"):
            with FoundryMemoryClient.from_env():
                pytest.fail(f"accepted a different {field}")
        monkeypatch.setenv(variable, expected)


@pytest.mark.parametrize("endpoint", [f"[{ENDPOINT}]({ENDPOINT})", "http://example.com", f"{ENDPOINT}?key=private"])
def test_invalid_endpoint_fails_before_cli_or_http(monkeypatch, endpoint):
    monkeypatch.setenv("FOUNDRY_PROJECT_ENDPOINT", endpoint)
    monkeypatch.setenv("FOUNDRY_MEMORY_STORE_NAME", STORE)
    monkeypatch.setenv("FOUNDRY_AUTH_MODE", "azure-cli")

    def unexpected(*args, **kwargs):
        pytest.fail("endpoint validation ran after authentication or transport setup")

    monkeypatch.setattr(foundry_memory, "_active_cli_account", unexpected)
    monkeypatch.setattr(foundry_memory, "build_opener", unexpected)
    with pytest.raises(ValueError, match="FOUNDRY_PROJECT_ENDPOINT must be a raw HTTPS URL") as failure:
        with FoundryMemoryClient.from_env():
            pytest.fail("accepted a malformed endpoint")
    assert "private" not in str(failure.value)


def test_preflight_checks_deployment_names_with_get_only(capsys):
    demo = Path(__file__).resolve().parents[1] / "examples" / "foundry_memory_demo.py"
    check_connectivity = run_path(str(demo))["check_connectivity"]
    routes = []

    def respond(request, *, timeout):
        assert request.get_method() == "GET" and request.data is None
        path = urlsplit(request.full_url).path
        routes.append(path)
        if path.endswith("/deployments"):
            return reply({"value": [{"name": "embed", "modelName": "text-embedding-3-small"}, {"name": "chat"}]})
        assert path == ROUTE
        return reply({"name": STORE, "definition": {
            "chat_model": "chat", "embedding_model": "embed", "options": {"user_profile_enabled": True},
        }})

    assert check_connectivity(client(respond)).body["name"] == STORE
    assert routes == ["/api/projects/example/deployments", ROUTE]
    output = capsys.readouterr().out
    assert "text-embedding-3-small" in output and KEY not in output


@pytest.mark.parametrize("saved_items_remain", [False, True])
def test_failed_async_update_preserves_safe_error_and_checks_cleanup(monkeypatch, capsys, saved_items_remain):
    demo = Path(__file__).resolve().parents[1] / "examples" / "foundry_memory_demo.py"
    run_demo = run_path(str(demo))["run_demo"]
    monkeypatch.setattr(foundry_memory, "sleep", lambda _: None)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "separate-provider-secret")
    calls = []
    scope = None

    def respond(request, *, timeout):
        nonlocal scope
        path = urlsplit(request.full_url).path
        method = request.get_method()
        calls.append((method, path))
        if path == ROUTE:
            return reply({"name": STORE})
        if path == f"{ROUTE}:update_memories":
            payload = json.loads(request.data)
            scope = payload["scope"]
            assert scope.startswith("memory-blog-") and scope.endswith("-a")
            assert payload["update_delay"] == 0
            assert "previous_update_id" not in payload
            return reply({"update_id": "failed-id", "status": "queued"})
        if path == f"{ROUTE}/updates/failed-id":
            assert request.data is None
            return reply({"update_id": "failed-id", "status": "failed", "error": {
                "code": "ModelAccessDenied", "param": "chat_model", "type": "authorization_error",
                "message": f"Deployment access denied. Authorization: Bearer {KEY}\n"
                           "api-key: 'separate-provider-secret'",
            }})
        assert json.loads(request.data) == {"scope": scope}
        if path == f"{ROUTE}:delete_scope":
            return reply({"scope": scope, "deleted": False})
        assert path == f"{ROUTE}/items:list"
        items = [{"scope": scope, "memory_id": "some-item", "content": "Synthetic entry"}] if saved_items_remain else []
        return reply({"data": items, "has_more": False})

    with pytest.raises(FoundryMemoryError, match="ended with status failed") as failure:
        run_demo(client(respond))
    assert calls == [
        ("GET", ROUTE), ("POST", f"{ROUTE}:update_memories"), ("GET", f"{ROUTE}/updates/failed-id"),
        ("POST", f"{ROUTE}:delete_scope"), ("POST", f"{ROUTE}/items:list"),
    ]
    assert failure.value.code == "ModelAccessDenied"
    assert failure.value.operation_error == {
        "code": "ModelAccessDenied", "parameter": "chat_model", "type": "authorization_error",
        "request_id": "fixture-request",
        "message": "Deployment access denied. Authorization: Bearer [redacted] api-key: [redacted]",
    }
    assert KEY not in str(failure.value) and "separate-provider-secret" not in str(failure.value)
    output = capsys.readouterr()
    receipt = json.loads(output.out.splitlines()[-1])
    assert not receipt["deleted"]
    assert receipt["outcome"] == ("deletion_unconfirmed" if saved_items_remain else "no_saved_items_observed")
    assert bool(output.err) is saved_items_remain


def test_update_result_command_only_reads_the_record(monkeypatch, capsys):
    from contextlib import nullcontext
    import sys

    demo = Path(__file__).resolve().parents[1] / "examples" / "foundry_memory_demo.py"
    main = run_path(str(demo))["main"]
    requests = []

    def respond(request, *, timeout):
        requests.append(request)
        return reply({"update_id": "recorded-id", "status": "failed",
                      "error": {"message": "Processing model failed."}})

    monkeypatch.setattr(FoundryMemoryClient, "from_env", lambda: nullcontext(client(respond)))
    monkeypatch.setattr(sys, "argv", [str(demo), "--update-result", "recorded-id"])
    assert main() == 0
    request, = requests
    assert request.get_method() == "GET" and request.data is None
    assert urlsplit(request.full_url).path == f"{ROUTE}/updates/recorded-id"
    assert urlsplit(request.full_url).query == "api-version=v1"
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert result["error"]["message"] == "Processing model failed."
    assert result["error"]["request_id"] == "fixture-request"

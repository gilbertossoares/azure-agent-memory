"""Small client for the Foundry project Memory Store REST API."""

import json
import os
import re
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic, sleep, time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID

from memory_lab.adapters import MemoryExcerpt

API_VERSION = "v1"
FEATURES = "MemoryStores=V1Preview"
TOKEN_SCOPE = "https://ai.azure.com/.default"
PROJECT_ENDPOINT = re.compile(
    r"https://[a-z0-9][a-z0-9-]*\.services\.ai\.azure\.com/api/projects/[A-Za-z0-9_.-]+"
)


class FoundryMemoryError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, code: str | None = None,
                 operation_error: dict | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.operation_error = operation_error


def _active_cli_account() -> dict[str, str]:
    try:
        result = subprocess.run(
            ["az", "account", "show", "--only-show-errors",
             "--query", "{subscription_id:id,tenant_id:tenantId,state:state}", "--output", "json"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        account = json.loads(result.stdout)
        if not isinstance(account, dict) or account.get("state") != "Enabled":
            raise ValueError
        context = {field: str(UUID(account[field])) for field in ("subscription_id", "tenant_id")}
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError, AttributeError):
        raise FoundryMemoryError(
            "Could not read an enabled Azure CLI subscription and tenant. Check az login, az account show, "
            "and access to the Azure CLI configuration directory."
        ) from None
    for field, label in (("subscription_id", "subscription"), ("tenant_id", "tenant")):
        variable = f"FOUNDRY_AZURE_{field.upper()}"
        expected = os.environ.get(variable, "").strip()
        if expected and str(UUID(expected)) != context[field]:
            raise FoundryMemoryError(f"The active Azure CLI {label} differs from {variable}")
    return context


@dataclass(frozen=True)
class MemoryResponse:
    body: dict
    latency_ms: float
    request_id: str | None
    operation_error: dict | None = None

    @property
    def usage(self) -> dict | None:
        return (self.body.get("result") or self.body).get("usage")

    def items(self, scope: str) -> list[dict]:
        """Read a scoped search response or a page of stored items."""
        if "memories" in self.body:
            items = [entry["memory_item"] for entry in self.body["memories"]]
        else:
            items = self.body["data"]
        if any(item.get("scope") != scope for item in items):
            raise FoundryMemoryError("Foundry returned a memory outside the requested scope")
        return items

    def excerpts(self, scope: str) -> tuple[MemoryExcerpt, ...]:
        return tuple(MemoryExcerpt(text=item["content"]) for item in self.items(scope))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep credentials bound to the configured project host.
        return None


def _path_segment(value: str) -> str:
    if not value or value in {".", ".."} or any(char in value for char in "/\\"):
        raise ValueError("Expected a non-empty Foundry store or item identifier")
    return quote(value, safe="")


def _project_endpoint(value: str) -> str:
    endpoint = value.strip().rstrip("/")
    if not PROJECT_ENDPOINT.fullmatch(endpoint) or endpoint.rsplit("/", 1)[-1] in {".", ".."}:
        raise ValueError(
            "FOUNDRY_PROJECT_ENDPOINT must be a raw HTTPS URL ending in /api/projects/<project>. "
            "Copy the URL without Markdown link formatting."
        )
    return endpoint


def _diagnostic(value: object, credential: str) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[\w.:-]{1,128}", value) and credential not in value:
        return value
    return None


def _update_error_details(error: object, credential: str, request_id: str | None) -> dict | None:
    if not isinstance(error, dict):
        return None
    secrets = [credential, *(os.environ.get(name, "") for name in (
        "FOUNDRY_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_CHAT_API_KEY",
        "AZURE_OPENAI_EMBEDDING_API_KEY", "AZURE_CLIENT_SECRET",
    ))]

    def scrub(text: str) -> str:
        for secret in sorted(filter(None, secrets), key=len, reverse=True):
            text = text.replace(secret, "[redacted]")
        return text

    def identifier(field: str) -> str | None:
        value = error.get(field)
        return _diagnostic(scrub(value), credential) if isinstance(value, str) else None

    message = error.get("message")
    if isinstance(message, str):
        message = scrub(message)
        message = re.sub(
            r"(?i)(\bBearer\s+)[\w./+=-]+|"
            r"((?:api[-_ ]?key|access[-_ ]?token|client[-_ ]?secret)[\"']?\s*[:=]\s*)"
            r"(?:[\"'][^\"']*[\"']|[^\s,;&]+)",
            lambda match: (match.group(1) or match.group(2)) + "[redacted]", message,
        )
        message = re.sub(r"\beyJ[\w-]+\.[\w-]+\.[\w-]+\b", "[redacted]", message)
        message = " ".join("".join(char if char.isprintable() else " " for char in message).split())[:1000] or None
    else:
        message = None
    return {"code": identifier("code"), "message": message, "parameter": identifier("param"),
            "type": identifier("type"), "request_id": request_id}


def user_message(text: str) -> dict:
    return {"type": "message", "role": "user", "content": text}


class FoundryMemoryClient:
    def __init__(
        self, endpoint: str, store: str, access_token: Callable[[], str],
        *, timeout: float = 15, open_request=None,
    ) -> None:
        self.endpoint = _project_endpoint(endpoint)
        if timeout <= 0:
            raise ValueError("Request timeout must be positive")
        self.store = f"/memory_stores/{_path_segment(store)}"
        self.access_token = access_token
        self.azure_cli_account: dict[str, str] | None = None
        self.timeout = timeout
        self.open_request = open_request or build_opener(_NoRedirect).open

    @classmethod
    @contextmanager
    def from_env(cls) -> Iterator["FoundryMemoryClient"]:
        endpoint = os.environ.get("FOUNDRY_PROJECT_ENDPOINT", "").strip()
        store = os.environ.get("FOUNDRY_MEMORY_STORE_NAME", "").strip()
        if not endpoint or not store:
            raise ValueError("Set FOUNDRY_PROJECT_ENDPOINT and FOUNDRY_MEMORY_STORE_NAME")
        endpoint = _project_endpoint(endpoint)
        mode = os.environ.get("FOUNDRY_AUTH_MODE", "entra").strip().lower()
        if mode == "api-key":
            raise FoundryMemoryError(
                "Foundry Memory Store operations require Entra OAuth. FOUNDRY_API_KEY cannot authenticate this demo. "
                "Use FOUNDRY_AUTH_MODE=azure-cli or entra with an approved identity and Foundry project access."
            )
        if mode not in {"entra", "azure-cli"}:
            raise ValueError("FOUNDRY_AUTH_MODE must be azure-cli or entra")

        from azure.core.exceptions import AzureError
        from azure.identity import AzureCliCredential, DefaultAzureCredential

        account = _active_cli_account() if mode == "azure-cli" else None
        selected = AzureCliCredential() if mode == "azure-cli" else DefaultAzureCredential()
        with selected as credential:
            cached_token = None

            def token() -> str:
                nonlocal cached_token
                try:
                    if cached_token is None or cached_token.expires_on <= time() + 60:
                        cached_token = credential.get_token(TOKEN_SCOPE)
                    return cached_token.token
                except AzureError:
                    source = " from the active Azure CLI session" if account else ""
                    raise FoundryMemoryError(f"Could not obtain a Foundry Entra token{source}") from None

            client = cls(endpoint, store, token)
            client.azure_cli_account = account
            yield client

    def _request(
        self, method: str, path: str, *, body: dict | None = None, timeout: float | None = None,
    ) -> MemoryResponse:
        credential = self.access_token()
        headers = {"Accept": "application/json", "Foundry-Features": FEATURES, "Authorization": f"Bearer {credential}"}
        data = None if body is None else json.dumps(body).encode("utf-8")
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = Request(f"{self.endpoint}{path}?api-version={API_VERSION}", data, headers, method=method)
        start = monotonic()
        try:
            with self.open_request(request, timeout=timeout if timeout is not None else self.timeout) as response:
                payload = json.load(response)
                request_id = (response.headers.get("x-request-id") or response.headers.get("x-ms-request-id")
                              or response.headers.get("apim-request-id"))
        except HTTPError as error:
            with error:
                try:
                    details = json.load(error)
                    details = details.get("error", {}) if isinstance(details, dict) else {}
                    code = _diagnostic(details.get("code"), credential) if isinstance(details, dict) else None
                except (ValueError, OSError):
                    code = None
                code = code or _diagnostic(error.headers.get("x-ms-error-code"), credential)
                raw_id = error.headers.get("x-request-id") or error.headers.get("x-ms-request-id")
                request_id = _diagnostic(raw_id, credential)
            message = f"Foundry Memory {method} {path} returned HTTP {error.code}"
            if code or request_id:
                message += f" (code {code or 'unknown'}, request ID {request_id or 'unknown'})"
            if code and ("apiversion" in code.lower().replace("_", "") or code == "UnsupportedFeature"):
                message += f". Verify api-version={API_VERSION} and the Memory preview feature for this project"
            elif error.code == 401:
                message += ". Authentication failed. Check the Entra identity and Foundry token audience"
            elif error.code == 403:
                message += ". Authorization failed. Check project permissions for this operation"
            elif error.code == 404:
                message += ". Resource or route was not found. Check the project, store name, and Memory availability"
            raise FoundryMemoryError(message, status=error.code, code=code) from None
        except (URLError, TimeoutError, OSError):
            raise FoundryMemoryError(f"Could not reach the Foundry project for {method} {path}. Check the endpoint and network") from None
        except ValueError:
            raise FoundryMemoryError(f"Foundry Memory {method} {path} did not return usable JSON") from None
        if not isinstance(payload, dict):
            raise FoundryMemoryError(f"Foundry Memory {method} {path} returned an unexpected response")
        request_id = _diagnostic(request_id, credential)
        operation_error = None
        if path == f"{self.store}:update_memories" or path.startswith(f"{self.store}/updates/"):
            operation_error = _update_error_details(payload.pop("error", None), credential, request_id)
        return MemoryResponse(payload, (monotonic() - start) * 1000, request_id, operation_error)

    def get_store(self) -> MemoryResponse:
        return self._request("GET", self.store)

    def list_deployments(self) -> MemoryResponse:
        return self._request("GET", "/deployments")

    def get_update_result(self, update_id: str, *, timeout: float | None = None) -> MemoryResponse:
        # Use the documented status route. Never forward credentials to an operation URL.
        response = self._request("GET", f"{self.store}/updates/{_path_segment(update_id)}", timeout=timeout)
        if response.body.get("update_id") != update_id:
            raise FoundryMemoryError("Foundry returned a different memory update ID")
        return response

    def update(
        self, scope: str, text: str, *, previous_update_id: str | None = None,
        wait_seconds: float = 120, poll_seconds: float = 2,
    ) -> MemoryResponse:
        if wait_seconds <= 0 or poll_seconds <= 0:
            raise ValueError("Update wait and poll interval must be positive")
        body = {"scope": scope, "items": [user_message(text)], "update_delay": 0}
        if previous_update_id is not None:
            body["previous_update_id"] = previous_update_id
        started = monotonic()
        deadline = started + wait_seconds
        response = self._request("POST", f"{self.store}:update_memories", body=body,
                                 timeout=min(self.timeout, wait_seconds))
        update_id = response.body.get("update_id")
        if not isinstance(update_id, str) or not update_id:
            raise FoundryMemoryError("Foundry did not return a memory update ID")
        while response.body.get("status") in {"queued", "in_progress"}:
            remaining = deadline - monotonic()
            if remaining <= poll_seconds:
                raise FoundryMemoryError(f"Memory update {update_id} is still pending at the polling deadline")
            sleep(poll_seconds)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise FoundryMemoryError(f"Memory update {update_id} is still pending at the polling deadline")
            response = self.get_update_result(update_id, timeout=min(self.timeout, remaining))
        status = response.body.get("status")
        if status != "completed":
            state = status if status in {"failed", "superseded"} else "unknown"
            details = response.operation_error or {"request_id": response.request_id}
            raise FoundryMemoryError(
                f"Memory update {update_id} ended with status {state}. {json.dumps(details)}",
                code=details.get("code"), operation_error=details,
            )
        return MemoryResponse(response.body, (monotonic() - started) * 1000, response.request_id)

    def search(self, scope: str, query: str | None = None) -> MemoryResponse:
        body = {"scope": scope, "options": {"max_memories": 5}}
        if query is not None:
            body["items"] = [user_message(query)]
        return self._request("POST", f"{self.store}:search_memories", body=body)

    def list_items(self, scope: str) -> MemoryResponse:
        return self._request("POST", f"{self.store}/items:list", body={"scope": scope})

    def delete_item(self, memory_id: str) -> MemoryResponse:
        return self._request("DELETE", f"{self.store}/items/{_path_segment(memory_id)}")

    def reset_scope(self, scope: str) -> MemoryResponse:
        return self._request("POST", f"{self.store}:delete_scope", body={"scope": scope})

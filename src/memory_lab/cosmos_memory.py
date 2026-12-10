"""Small adapter over the official Cosmos DB Agent Memory Toolkit."""

import os
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from time import perf_counter

from memory_lab.adapters import MemoryExcerpt
from memory_lab.azure_providers import azure_base_url

CONTAINERS = ("memories", "memories_turns", "memories_summaries", "counter")
# Explicit process_now owns each extraction. Zero cadences also skip background counter writes.
MANUAL_CADENCE = dict.fromkeys((
    "FACT_EXTRACTION_EVERY_N", "THREAD_SUMMARY_EVERY_N", "EPISODE_EVAL_EVERY_N",
    "USER_SUMMARY_EVERY_N", "DEDUP_EVERY_N",
), 0)


@dataclass(frozen=True)
class CosmosMemorySettings:
    endpoint: str
    database: str
    model_endpoint: str
    chat_deployment: str
    embedding_deployment: str
    account_key: str | None = field(repr=False)
    model_key: str = field(repr=False)

    @classmethod
    def from_env(cls) -> "CosmosMemorySettings":
        mode = os.getenv("COSMOS_DB_AUTH_MODE", "azure-cli").strip().lower()
        endpoint = os.getenv("COSMOS_DB_ENDPOINT", "").strip()
        key = None
        if mode == "key":
            connection = os.getenv("COSMOS_DB_CONNECTION_STRING", "").strip()
            key = os.getenv("COSMOS_DB_ACCOUNT_KEY", "").strip()
            if connection and (endpoint or key):
                raise ValueError("Use COSMOS_DB_CONNECTION_STRING by itself or set the endpoint and account key")
            if connection:
                fields = dict(part.split("=", 1) for part in connection.split(";") if "=" in part)
                endpoint = fields.get("AccountEndpoint", "")
                key = fields.get("AccountKey", "")
            if not key:
                raise ValueError("Set a Cosmos DB account key or a connection string containing AccountKey")
        elif mode != "azure-cli":
            raise ValueError("COSMOS_DB_AUTH_MODE must be azure-cli or key")
        if not re.fullmatch(r"https://[a-z0-9][a-z0-9-]*\.documents\.azure\.com(?::443)?/?", endpoint):
            raise ValueError("Set a raw Azure Cosmos DB for NoSQL account endpoint")
        model_key = os.getenv("COSMOS_MEMORY_OPENAI_API_KEY", "").strip()
        if not model_key:
            raise ValueError("Set COSMOS_MEMORY_OPENAI_API_KEY for memory processing")
        model_endpoint = azure_base_url(os.getenv("COSMOS_MEMORY_OPENAI_ENDPOINT", "")).removesuffix("/openai/v1/")
        return cls(
            endpoint=endpoint, database=os.getenv("COSMOS_DB_DATABASE", "memory_blog"),
            model_endpoint=model_endpoint,
            chat_deployment=os.getenv("COSMOS_MEMORY_CHAT_DEPLOYMENT", "gpt-4.1-mini"),
            embedding_deployment=os.getenv("COSMOS_MEMORY_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
            account_key=key, model_key=model_key,
        )


@asynccontextmanager
async def toolkit_client(settings: CosmosMemorySettings, tenant: str) -> AsyncIterator[tuple]:
    """Configure an unconnected SDK client. The caller chooses how and when to connect."""
    from azure.cosmos.agent_memory.aio import AsyncCosmosMemoryClient
    from azure.identity.aio import AzureCliCredential

    async with AsyncExitStack() as stack:
        credential = settings.account_key or await stack.enter_async_context(AzureCliCredential())
        sdk = await stack.enter_async_context(AsyncCosmosMemoryClient(
            cosmos_endpoint=settings.endpoint,
            cosmos_database=settings.database,
            cosmos_container=CONTAINERS[0],
            cosmos_credential=credential,
            ai_foundry_endpoint=settings.model_endpoint,
            ai_foundry_api_key=settings.model_key,
            chat_deployment_name=settings.chat_deployment,
            embedding_deployment_name=settings.embedding_deployment,
            embedding_dimensions=1536,
            use_default_credential=False,
            enable_turn_embeddings=False,
            cadence_thresholds=MANUAL_CADENCE,
            tenant_id=tenant,
        ))
        yield sdk, credential


@dataclass
class Operation:
    latency_ms: float = 0
    # The toolkit methods return records or results without provider usage.
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    embedding_tokens: int | None = None
    request_units: float | None = None


@contextmanager
def measure():
    operation = Operation()
    start = perf_counter()
    try:
        yield operation
    finally:
        operation.latency_ms = round((perf_counter() - start) * 1000, 2)


class CosmosMemory:
    """Use the Toolkit's extraction, reconciliation, search and item deletion directly."""

    def __init__(self, sdk, tenant: str) -> None:
        self.sdk = sdk
        self.tenant = tenant

    async def save(self, user: str, thread: str, text: str) -> str:
        turn = await self.sdk.upsert_memory(user_id=user, thread_id=thread, role="user", content=text)
        await self.sdk.process_now(user_id=user, thread_id=thread)
        return turn

    def _scoped(self, user: str, records: list[dict]) -> list[dict]:
        if any(record.get("tenant_id") != self.tenant or record.get("user_id") != user for record in records):
            raise ValueError("The Toolkit returned a record outside the requested owner partition")
        return records

    async def retrieve(self, user: str, query: str) -> list[dict]:
        return self._scoped(user, await self.sdk.search_cosmos(query, user_id=user, top_k=5))

    async def inspect(self, user: str) -> list[dict]:
        return self._scoped(user, await self.sdk.get_memories(user_id=user, include_superseded=True))

    async def delete_fact(self, user: str, record: dict) -> None:
        self._scoped(user, [record])
        if record.get("type") != "fact":
            raise ValueError("The preference demo expects a derived fact")
        await self.sdk.delete_memory(record["id"], user_id=user, memory_type="fact")

    @staticmethod
    def excerpts(records: list[dict]) -> tuple[MemoryExcerpt, ...]:
        return tuple(MemoryExcerpt(text=record["content"]) for record in records)


async def cleanup_owner(database, tenant: str, user: str) -> tuple[Operation, int]:
    """Sweep only the generated owner partition, including summaries and conflict links."""
    from azure.cosmos.exceptions import CosmosResourceNotFoundError

    partition = [tenant, user]
    params = [{"name": "@tenant", "value": tenant}, {"name": "@user", "value": user}]
    acknowledged = 0
    charges = []

    def record_charge(headers, _):
        value = headers.get("x-ms-request-charge")
        charges.append(float(value) if value is not None else None)

    with measure() as time:
        for name in CONTAINERS:
            container = database.get_container_client(name)
            records = container.query_items(
                query="SELECT VALUE c.id FROM c WHERE c.tenant_id = @tenant AND c.user_id = @user",
                parameters=params,
                partition_key=partition,
            )
            # Finish enumerating the partition before changing it.
            ids = [item_id async for item_id in records]
            for item_id in ids:
                try:
                    await container.delete_item(item_id, partition_key=partition, response_hook=record_charge)
                    acknowledged += 1
                except CosmosResourceNotFoundError:
                    continue
        if acknowledged and len(charges) == acknowledged and None not in charges:
            time.request_units = round(sum(charges), 3)
    return time, acknowledged

import asyncio
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock, Mock

import pytest

from memory_lab.cosmos_memory import CONTAINERS, CosmosMemory, CosmosMemorySettings, toolkit_client


def test_toolkit_adapter_delegates_and_rejects_foreign_delete():
    sdk = Mock()
    sdk.upsert_memory = AsyncMock(return_value="turn-id")
    sdk.process_now = AsyncMock()
    fact = {"id": "fact-id", "tenant_id": "demo", "user_id": "alice", "type": "fact", "content": "Prefers Flask"}
    sdk.search_cosmos = AsyncMock(return_value=[fact])
    sdk.get_memories = AsyncMock(return_value=[fact])
    sdk.delete_memory = AsyncMock()
    memory = CosmosMemory(sdk, "demo")

    async def run():
        assert await memory.save("alice", "thread", "Flask") == "turn-id"
        assert await memory.retrieve("alice", "Framework?") == [fact]
        assert await memory.inspect("alice") == [fact]
        with pytest.raises(ValueError, match="outside the requested owner"):
            await memory.delete_fact("bob", fact)
        await memory.delete_fact("alice", fact)
        assert memory.excerpts([fact])[0].text == "Prefers Flask"

    asyncio.run(run())
    sdk.process_now.assert_awaited_once_with(user_id="alice", thread_id="thread")
    sdk.search_cosmos.assert_awaited_once_with("Framework?", user_id="alice", top_k=5)
    sdk.get_memories.assert_awaited_once_with(user_id="alice", include_superseded=True)
    sdk.delete_memory.assert_awaited_once_with("fact-id", user_id="alice", memory_type="fact")


def test_cleanup_only_deletes_items_in_the_supplied_partition(capsys):
    pytest.importorskip("azure.cosmos.exceptions")
    cleanup = run_path(str(Path(__file__).parents[1] / "examples/cosmos_memory_demo.py"))["cleanup"]
    items = {name: {"demo": [f"{name}-id"], "existing": ["keep"]} for name in CONTAINERS}
    calls = []

    class Container:
        def __init__(self, name):
            self.name = name

        async def query_items(self, *, query, parameters, partition_key):
            assert partition_key == ["run", "demo"]
            assert [p["value"] for p in parameters] == partition_key
            for item_id in list(items[self.name]["demo"]):
                yield item_id

        async def delete_item(self, item_id, *, partition_key, response_hook):
            assert partition_key == ["run", "demo"]
            calls.append((self.name, item_id))
            items[self.name]["demo"].remove(item_id)
            response_hook({"x-ms-request-charge": "2.5"}, None)

    db = Mock()
    db.get_container_client.side_effect = Container
    asyncio.run(cleanup(db, "run", "demo"))
    assert calls == [(name, f"{name}-id") for name in CONTAINERS]
    assert all(not data["demo"] and data["existing"] == ["keep"] for data in items.values())
    assert '"request_units": 10.0' in capsys.readouterr().out


def test_connection_string_and_processing_key_are_separate(monkeypatch):
    monkeypatch.delenv("COSMOS_DB_ENDPOINT", raising=False)
    monkeypatch.delenv("COSMOS_DB_ACCOUNT_KEY", raising=False)
    monkeypatch.setenv("COSMOS_DB_AUTH_MODE", "key")
    monkeypatch.setenv("COSMOS_DB_CONNECTION_STRING",
                       "AccountEndpoint=https://example.documents.azure.com:443/;AccountKey=account-secret==;")
    monkeypatch.setenv("COSMOS_MEMORY_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("COSMOS_MEMORY_OPENAI_API_KEY", "processing-secret")
    settings = CosmosMemorySettings.from_env()
    assert settings.account_key == "account-secret=="
    assert settings.model_key == "processing-secret"
    assert settings.model_endpoint == "https://example.openai.azure.com"
    assert "secret" not in repr(settings)


def test_real_optional_toolkit_connect_reads_existing_topology_only(monkeypatch):
    cosmos = pytest.importorskip("azure.cosmos.aio")
    pytest.importorskip("azure.cosmos.agent_memory.aio")
    reads = []

    class FakeCosmos:
        def __init__(self, endpoint, *, credential, **kwargs):
            assert endpoint == "https://example.documents.azure.com/"
            assert credential == "cosmos-key"

        def get_database_client(self, name):
            assert name == "memory_blog"
            return self

        def get_container_client(self, name):
            container = Mock(id=name)

            async def read():
                reads.append(name)
                return {"partitionKey": {"paths": ["/tenant_id", "/user_id"], "kind": "MultiHash"}}

            container.read = read
            return container

        async def close(self):
            pass

    monkeypatch.setattr(cosmos, "CosmosClient", FakeCosmos)
    settings = CosmosMemorySettings(
        "https://example.documents.azure.com/", "memory_blog", "https://example.openai.azure.com",
        "gpt-4.1-mini", "text-embedding-3-small", "cosmos-key", "processing-key",
    )

    async def run():
        async with toolkit_client(settings, "cosmos-blog-offline") as (sdk, _):
            assert reads == []
            await sdk.connect_cosmos()

    asyncio.run(run())
    assert set(reads) == set(CONTAINERS)

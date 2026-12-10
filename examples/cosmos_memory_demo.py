"""Save, reconcile, retrieve and delete synthetic preferences with Agent Memory Toolkit."""

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from importlib.metadata import version
from uuid import uuid4

from memory_lab.cosmos_memory import (
    CONTAINERS, CosmosMemory, CosmosMemorySettings, cleanup_owner, measure, toolkit_client,
)

QUESTION = "Which Python web framework do I prefer for new projects?"


def show(step, operation, **result):
    print(json.dumps({"step": step, **asdict(operation), **result}), flush=True)


def excerpts(records):
    fields = ("id", "type", "content", "superseded_by", "merged_from", "conflicts_with")
    return [{field: record[field] for field in fields if field in record} for record in records]


async def recall(memory, user, label):
    with measure() as time:
        records = await memory.retrieve(user, QUESTION)
    show(label, time, records=excerpts(records))
    return records


async def cleanup(database, tenant, user):
    operation, acknowledged = await cleanup_owner(database, tenant, user)
    show("cleanup synthetic owner", operation, tenant=tenant, user=user, acknowledged_deletes=acknowledged,
         request_units_scope="acknowledged item deletes" if operation.request_units is not None else None)


async def run_demo(memory, database):
    # The CLI accepts no tenant, user or thread override for the demo.
    user, other = "reader-a", "reader-b"
    thread = "framework-preference"
    created = []
    cleanup_failures = []
    try:
        created.append(user)
        with measure() as time:
            turn = await memory.save(user, thread, "For new Python projects, my preferred web framework is Flask.")
        show("save and process Flask", time, turn_id=turn)
        await recall(memory, user, "fresh retrieval after Flask")
        with measure() as time:
            initial = await memory.inspect(user)
        show("inspect initial persisted facts", time, records=excerpts(initial))

        with measure() as time:
            turn = await memory.save(user, thread, "I changed my preferred Python web framework from Flask to FastAPI. I now prefer FastAPI for new projects.")
        show("save and process FastAPI", time, turn_id=turn)
        current = await recall(memory, user, "fresh retrieval after FastAPI")

        created.append(other)
        with measure() as time:
            turn = await memory.save(other, thread, "For new Python projects, my preferred web framework is Django.")
        show("save and process Django in the second owner", time, turn_id=turn)
        second = await recall(memory, other, "fresh retrieval for the second owner")

        with measure() as time:
            inventory = await memory.inspect(user)
        before = {record["id"]: record["content"] for record in initial}
        persisted = {record["id"]: record["content"] for record in inventory}
        show("inspect persisted derived memories", time, records=excerpts(inventory),
             new_record_ids=sorted(persisted.keys() - before.keys()),
             missing_record_ids=sorted(before.keys() - persisted.keys()),
             changed_content_ids=sorted(key for key in before.keys() & persisted.keys()
                                        if before[key] != persisted[key]),
             second_owner_reports_django=any("django" in record["content"].casefold() for record in second),
             first_owner_values_in_second_results=any(
                 any(name in r["content"].casefold() for name in ("flask", "fastapi")) for r in second
             ))

        target = next((record for record in current if record.get("type") == "fact"
                       and "fastapi" in record["content"].casefold()), None)
        if target is None:
            raise ValueError("Search returned no FastAPI fact to delete. Inspect the extraction results above.")
        with measure() as time:
            await memory.delete_fact(user, target)
        show("delete the retrieved FastAPI fact", time, record_id=target["id"], acknowledged=True)
        after = await recall(memory, user, "fresh retrieval after deleting the target")
        print(json.dumps({
            "target_id_still_retrieved": any(r["id"] == target["id"] for r in after),
            "fastapi_still_mentioned": any("fastapi" in r["content"].casefold() for r in after),
        }), flush=True)
    finally:
        for owner in created:
            try:
                await cleanup(database, memory.tenant, owner)
            except Exception as error:
                cleanup_failures.append(owner)
                print(f"Cleanup unconfirmed for {memory.tenant}/{owner} ({type(error).__name__}).", file=sys.stderr)
    if cleanup_failures:
        raise ValueError("Cleanup was not confirmed for every synthetic owner")


async def main(check):
    from azure.cosmos.aio import CosmosClient

    settings = CosmosMemorySettings.from_env()
    if os.getenv("MEMORY_PROCESSOR_OWNER", "").strip().lower() == "durable":
        raise ValueError("Use an in-process store without a Durable Functions processor")
    tenant = f"cosmos-blog-{uuid4().hex}"
    async with toolkit_client(settings, tenant) as (sdk, credential):
        with measure() as time:
            await sdk.connect_cosmos()
        show("existing Cosmos DB store connected", time, database=settings.database, containers=CONTAINERS,
             toolkit_version=version("azure-cosmos-agent-memory"), processing_chat=settings.chat_deployment,
             processing_embedding=settings.embedding_deployment, tenant=tenant)
        if not check:
            async with CosmosClient(settings.endpoint, credential=credential) as cosmos:
                await run_demo(CosmosMemory(sdk, tenant), cosmos.get_database_client(settings.database))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="read existing Cosmos container metadata only")
    mode.add_argument("--live", action="store_true", help="run inference and write and delete synthetic Cosmos items")
    try:
        asyncio.run(main(parser.parse_args().check))
    except Exception as error:
        # Provider exceptions may include connection details and credentials.
        status = getattr(error, "status_code", None)
        if isinstance(error, ImportError):
            print("Install the optional Toolkit with: uv sync --locked --extra cosmos", file=sys.stderr)
        elif type(error) is ValueError:
            print(error, file=sys.stderr)
        else:
            print(f"Cosmos Memory demo failed ({type(error).__name__}, status={status}).", file=sys.stderr)
        raise SystemExit(1) from None

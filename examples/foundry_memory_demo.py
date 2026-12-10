"""Demonstrate Foundry Memory with two disposable synthetic user scopes."""

import argparse
import json
import re
import sys
from uuid import uuid4

from memory_lab.foundry_memory import API_VERSION, FoundryMemoryClient, FoundryMemoryError, MemoryResponse
from memory_lab.provider_runtime import ProviderFailure

QUESTION = "Which Python web framework do I prefer for new projects?"


def show(step: str, response: MemoryResponse, **details) -> None:
    print(json.dumps({
        "step": step, "latency_ms": round(response.latency_ms, 2),
        "request_id": response.request_id, "usage": response.usage, **details,
    }), flush=True)


def check_connectivity(client: FoundryMemoryClient) -> MemoryResponse:
    """Read project and store metadata without adding or deleting memories."""
    project = client.list_deployments()
    deployments = project.body.get("value")
    if not isinstance(deployments, list):
        raise FoundryMemoryError("Foundry did not return a deployment list for the project endpoint")
    show("project access and token verified", project, endpoint=client.endpoint,
         api_version=API_VERSION, azure_cli_account=client.azure_cli_account)

    store = client.get_store()
    definition = store.body.get("definition")
    if not isinstance(definition, dict) or not all(
        isinstance(definition.get(field), str) and definition[field] for field in ("chat_model", "embedding_model")
    ):
        raise FoundryMemoryError("The Memory Store did not report both configured model deployments")
    options = definition.get("options") or {}
    by_name = {item.get("name"): item for item in deployments if isinstance(item, dict)}
    processing_models = {}
    missing = []
    for role, field in (("chat", "chat_model"), ("embedding", "embedding_model")):
        name = definition[field]
        metadata = by_name.get(name)
        processing_models[role] = {
            "deployment": name, "listed": metadata is not None,
            "model": metadata.get("modelName") if metadata else None,
            "model_version": metadata.get("modelVersion") if metadata else None,
        }
        if metadata is None:
            missing.append(name)
    show("memory store accessible", store, name=store.body.get("name"), processing_models=processing_models,
         options={field: options.get(field) for field in (
             "user_profile_enabled", "chat_summary_enabled", "procedural_memory_enabled", "default_ttl_seconds",
         )})
    if missing:
        if project.body.get("nextLink"):
            raise FoundryMemoryError("Could not confirm both Memory processing deployments on the first project deployment page")
        raise FoundryMemoryError(f"Memory processing deployment missing from the project: {', '.join(missing)}")
    if options.get("user_profile_enabled") is False:
        raise FoundryMemoryError("The Memory Store has user profile memory disabled. Select a store that can retain the demo preference")
    return store


def mentions(items: list[dict], name: str) -> bool:
    return any(re.search(rf"\b{re.escape(name)}\b", item["content"], re.IGNORECASE) for item in items)


def recall(client: FoundryMemoryClient, scope: str, step: str) -> MemoryResponse:
    # A fresh profile read uses only the user scope, with no previous search or conversation.
    result = client.search(scope)
    show(step, result, scope=scope, memories=result.items(scope))
    return result


def generate_answer(scope: str, memory: MemoryResponse) -> None:
    from memory_lab.azure_providers import (
        AZURE_SYSTEM_INSTRUCTIONS, AzureDeployment, AzureGeneration, GenerationConfig, create_client,
    )
    from memory_lab.execution import ModelInput
    from memory_lab.models import Query
    from memory_lab.provider_runtime import ExecutionLimits, ProviderRuntime

    deployment = AzureDeployment.from_env("generation")
    config = GenerationConfig(profile="minimal")
    limits = ExecutionLimits(max_requests=1, max_generation_tokens=512, max_retries=0)
    runtime = ProviderRuntime(limits)
    with create_client(deployment, limits.timeout_seconds) as azure:
        result = AzureGeneration(deployment, config, runtime, azure).generate(ModelInput(
            query=Query(user_id=scope, session_id=uuid4().hex, position=1, text=QUESTION),
            context=memory.excerpts(scope), system_instructions=AZURE_SYSTEM_INSTRUCTIONS, seed=42,
        ))
    attempt = runtime.attempts[0]
    print(json.dumps({
        "step": "optional Azure OpenAI answer", "answer": result.answer, "outcome": result.provider_outcome,
        "model": attempt.returned_model, "latency_ms": round(attempt.latency_ms, 2),
        "usage": attempt.usage.model_dump(mode="json"),
    }), flush=True)


def run_demo(client: FoundryMemoryClient, *, answer: bool = False, store: MemoryResponse | None = None) -> None:
    store = store if store is not None else client.get_store()
    show("connected to memory store", store, name=store.body["name"])
    demo_id = f"memory-blog-{uuid4().hex}"
    primary, other = f"{demo_id}-a", f"{demo_id}-b"
    scopes_to_reset = []
    cleanup_failed = False
    try:
        scopes_to_reset.append(primary)
        saved = client.update(primary, "My preferred Python web framework for new projects is Flask.")
        show("save Flask and wait for extraction", saved, scope=primary, update_id=saved.body["update_id"])
        initial = recall(client, primary, "fresh recall after saving Flask").items(primary)

        updated = client.update(
            primary, "My preferred Python web framework has changed to FastAPI. I no longer prefer Flask.",
            previous_update_id=saved.body["update_id"],
        )
        show("update preference and wait for consolidation", updated,
             scope=primary, update_id=updated.body["update_id"])
        current = recall(client, primary, "fresh recall after updating to FastAPI")

        scopes_to_reset.append(other)
        other_update = client.update(other, "My preferred Python web framework for new projects is Django.")
        show("seed the separate user and wait", other_update, scope=other, update_id=other_update.body["update_id"])
        other_items = recall(client, other, "fresh recall for the second user").items(other)

        inventory = client.list_items(primary)
        stored_items = inventory.items(primary)
        show("inspect stored memory items", inventory, scope=primary, memories=stored_items,
             has_more=inventory.body.get("has_more"))
        target = next((item for item in stored_items if mentions([item], "FastAPI")), None)
        deleted = None
        if target is None:
            print(json.dumps({"step": "direct item deletion skipped", "reason": "FastAPI item absent",
                              "latency_ms": None, "usage": None}), flush=True)
        else:
            try:
                receipt = client.delete_item(target["memory_id"])
            except FoundryMemoryError as error:
                if error.status not in {404, 405, 501}:
                    raise
                print(json.dumps({"step": "direct item deletion unavailable", "reason": str(error),
                                  "latency_ms": None, "usage": None}), flush=True)
            else:
                deleted = receipt.body.get("deleted")
                show("direct memory item deletion", receipt, memory_id=receipt.body.get("memory_id"), deleted=deleted)

        after = recall(client, primary, "fresh recall after the direct deletion step").items(primary)
        updated_items = current.items(primary)
        print(json.dumps({
            "step": "observed memory behavior",
            "initially_retrieved_flask": mentions(initial, "Flask"),
            "retrieved_fastapi_after_update": mentions(updated_items, "FastAPI"),
            "mentioned_flask_after_update": mentions(updated_items, "Flask"),
            "second_scope_retrieved_its_own_preference": mentions(other_items, "Django"),
            "second_scope_retrieved_first_users_values": mentions(other_items, "Flask") or mentions(other_items, "FastAPI"),
            "item_delete_acknowledged": deleted,
            "target_item_retrieved_after_delete_step": (
                any(item["memory_id"] == target["memory_id"] for item in after) if target else None
            ),
            "fastapi_retrieved_after_delete_step": mentions(after, "FastAPI"),
            "behavioral_forgetting": None,
        }), flush=True)
        if answer:
            # This is a closed-book generation step using the saved pre-deletion excerpts.
            generate_answer(primary, current)
    finally:
        for scope in scopes_to_reset:
            try:
                reset = client.reset_scope(scope)
                deleted = reset.body.get("deleted")
                if deleted is True and reset.body.get("scope") == scope:
                    outcome = "deleted"
                elif deleted is False and reset.body.get("scope") == scope:
                    inventory = client.list_items(scope)
                    if not inventory.items(scope) and inventory.body.get("has_more") is False:
                        outcome = "no_saved_items_observed"
                    else:
                        outcome = "deletion_unconfirmed"
                else:
                    outcome = "deletion_unconfirmed"
                show("cleanup synthetic scope", reset, scope=scope, deleted=deleted, outcome=outcome)
                if outcome == "deletion_unconfirmed":
                    cleanup_failed = True
                    print(f"Scope reset was not confirmed for {scope}.", file=sys.stderr)
            except FoundryMemoryError as error:
                cleanup_failed = True
                print(f"Cleanup failed for {scope}. {error}", file=sys.stderr)
    if cleanup_failed:
        raise FoundryMemoryError("Cleanup was not confirmed for every synthetic scope")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="read project and store metadata without writing")
    mode.add_argument("--update-result", metavar="UPDATE_ID", help="read the result of a previously submitted update")
    mode.add_argument("--live", action="store_true", help="check connectivity, then write and delete synthetic data")
    parser.add_argument("--answer", action="store_true", help="also call the configured Azure OpenAI chat deployment once")
    args = parser.parse_args()
    if args.answer and not args.live:
        parser.error("--answer requires --live")
    try:
        with FoundryMemoryClient.from_env() as client:
            if args.update_result:
                result = client.get_update_result(args.update_result)
                show("memory update result", result, update_id=args.update_result, status=result.body.get("status"),
                     error=result.operation_error)
                return 0
            store = check_connectivity(client)
            if args.live:
                run_demo(client, answer=args.answer, store=store)
    except (FoundryMemoryError, ProviderFailure, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

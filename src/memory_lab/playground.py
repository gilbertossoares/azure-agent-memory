"""Memory Playground session state and adapters, without a Streamlit dependency."""

import asyncio
import os
from dataclasses import dataclass, field
from importlib.util import find_spec
from time import perf_counter
from uuid import uuid4

from memory_lab.adapters import MemoryExcerpt, TrialScope
from memory_lab.azure_providers import AZURE_SYSTEM_INSTRUCTIONS, AzureDeployment, AzureGeneration, GenerationConfig, create_client
from memory_lab.baselines import FullHistory, NoMemory
from memory_lab.cosmos_memory import CosmosMemory, CosmosMemorySettings, cleanup_owner, toolkit_client
from memory_lab.execution import ModelInput, StubModel
from memory_lab.foundry_memory import FoundryMemoryClient, FoundryMemoryError, _project_endpoint
from memory_lab.models import Message, Query, Strategy, Turn
from memory_lab.provider_runtime import Attempt, ExecutionLimits, ProviderFailure, ProviderRuntime
from memory_lab.vector_memory import VectorMemory

STRATEGIES = {
    "no_memory": "No Memory", "full_history": "Full History", "vector_memory": "FAISS Vector Memory (K=5)",
    "foundry_memory": "Foundry Memory", "cosmos_memory": "Cosmos DB Agent Memory Toolkit",
}
USERS = {"reader-a": "Reader A", "reader-b": "Reader B"}
MANAGED = {"foundry_memory", "cosmos_memory"}
SYSTEM = (AZURE_SYSTEM_INSTRUCTIONS + " If records conflict, say which preferences conflict. "
          "If the evidence explicitly says one preference superseded another, identify the latest preference.")


class AnswerGenerationError(ProviderFailure):
    def __init__(self, attempt: Attempt, api_key: str | None) -> None:
        super().__init__("Azure OpenAI could not generate an answer.")
        self.status_code = attempt.http_status
        self.details = {}
        for label, value in (
            ("Failure", attempt.error), ("Azure code", attempt.azure_error_code),
            ("Parameter", attempt.parameter), ("Inner code", attempt.inner_error_code),
            ("Request ID", attempt.request_id), ("Provider message", attempt.azure_error_message),
        ):
            if value and value != "[redacted provider message]":
                self.details[label] = value.replace(api_key, "[redacted]") if api_key else value


def configuration_errors() -> dict[str, str]:
    """Check only local settings. This function never constructs a provider client."""
    errors = {}
    try:
        _project_endpoint(os.getenv("FOUNDRY_PROJECT_ENDPOINT", ""))
        if not os.getenv("FOUNDRY_MEMORY_STORE_NAME", "").strip():
            raise ValueError
        if os.getenv("FOUNDRY_AUTH_MODE", "entra").strip().lower() not in {"entra", "azure-cli"}:
            raise ValueError
    except ValueError:
        errors["foundry_memory"] = (
            "Set FOUNDRY_PROJECT_ENDPOINT to the raw project URL, set FOUNDRY_MEMORY_STORE_NAME, "
            "and select FOUNDRY_AUTH_MODE=azure-cli or entra. See the Foundry setup instructions."
        )
    try:
        CosmosMemorySettings.from_env()
        if find_spec("azure.cosmos") is None or find_spec("azure.cosmos.agent_memory") is None:
            raise ImportError
        if os.getenv("MEMORY_PROCESSOR_OWNER", "").strip().lower() == "durable":
            raise ValueError("Set MEMORY_PROCESSOR_OWNER=inprocess for the demo store")
    except (ValueError, ImportError) as error:
        errors["cosmos_memory"] = (
            "Install the cosmos extra." if isinstance(error, ImportError)
            else "Configure Cosmos DB and the processing model variables in the Cosmos setup guide."
        )
    try:
        AzureDeployment.from_env("generation")
    except ValueError:
        errors["generation"] = (
            "Set the Azure OpenAI endpoint, chat deployment name, and Azure OpenAI credentials. "
            "The playground can use its offline placeholder until then."
        )
    return errors


def answer_configuration() -> dict[str, str]:
    """Summarize the effective chat configuration without requesting or showing credentials."""
    deployment = AzureDeployment.from_env("generation")
    config = {
        "Endpoint": deployment.base_url,
        "Deployment": deployment.deployment,
        "Authentication": deployment.auth_mode,
    }
    if deployment.auth_mode == "api-key":
        config["Key variable"] = (
            "AZURE_OPENAI_CHAT_API_KEY" if os.getenv("AZURE_OPENAI_CHAT_API_KEY") else "AZURE_OPENAI_API_KEY"
        )
    for name in ("AZURE_OPENAI_CHAT_API_KEY", "AZURE_OPENAI_API_KEY"):
        secret = os.getenv(name, "").strip()
        if secret:
            config = {label: value.replace(secret, "[redacted]") for label, value in config.items()}
    return config


@dataclass
class Conversation:
    thread: str = field(default_factory=lambda: uuid4().hex)
    turns: list[Turn] = field(default_factory=list)
    history: list[Turn] = field(default_factory=list)
    saved_update: str | None = None
    inventory: list[dict] = field(default_factory=list)
    context: list[dict] = field(default_factory=list)
    timings: list[dict] = field(default_factory=list)


def _turn_record(turn: Turn) -> dict:
    return {"id": turn.id, "conversation": turn.session_id, "user": turn.user_message.content,
            "assistant": turn.assistant_message.content}


def _record(record: dict) -> dict:
    fields = ("id", "memory_id", "type", "kind", "content", "conflicts_with", "source_turn_ids",
              "superseded_by", "merged_from")
    return {key: record[key] for key in fields if key in record}


def _timing(step: str, elapsed_ms: float, usage: dict | None = None) -> dict:
    usage = usage or {}
    return {
        "Operation": step, "ms": round(elapsed_ms, 2),
        "Input": usage.get("input_tokens"), "Output": usage.get("output_tokens"),
        "Cached input": usage.get("cached_input_tokens", (usage.get("input_tokens_details") or {}).get("cached_tokens")),
        "Embedding": usage.get("embedding_tokens"), "RU": usage.get("request_units"),
    }


def _elapsed(started: float) -> float:
    return (perf_counter() - started) * 1000


class Playground:
    def __init__(self) -> None:
        self.tenant = f"playground-{uuid4().hex}"
        self._conversations: dict[tuple[str, str], Conversation] = {}

    @classmethod
    def resume(cls, previous=None) -> "Playground":
        if isinstance(previous, cls):
            return previous
        lab = cls()
        if previous is not None:
            # A Streamlit rerun can load new code while retaining the old session object.
            lab.tenant = previous.tenant
            lab._conversations = previous._conversations
        return lab

    def conversation(self, strategy: str, owner: str) -> Conversation:
        if strategy not in STRATEGIES or owner not in USERS:
            raise ValueError("Choose a playground strategy and synthetic user")
        return self._conversations.setdefault((strategy, owner), Conversation())

    def foundry_scope(self, owner: str) -> str:
        if owner not in USERS:
            raise ValueError("Choose a synthetic playground user")
        return f"{self.tenant}-{owner}"

    def new_conversation(self, strategy: str, owner: str) -> None:
        state = self.conversation(strategy, owner)
        state.thread = uuid4().hex
        state.turns.clear()
        state.context.clear()
        state.timings.clear()
        if strategy == "full_history":
            state.history.clear()
            state.inventory.clear()

    def _local_context(self, strategy: str, owner: str, query: Query, state: Conversation):
        adapter = {"no_memory": NoMemory, "full_history": lambda: FullHistory(200),
                   "vector_memory": lambda: VectorMemory(5, top_k=5)}[strategy]()
        adapter.initialize(TrialScope(namespace=state.thread, run_id=self.tenant, strategy=Strategy(strategy),
                                      history_size=200, policy_mode="native"))
        try:
            adapter.ingest_batch(state.history)
            result = adapter.resolve(query)
            records = [_turn_record(turn) for turn in result.context]
            if result.vector_search:
                by_id = {hit.turn_id: hit for hit in result.vector_search.ranked_evidence}
                for record in records:
                    hit = by_id[record["id"]]
                    record.update(rank=hit.rank, similarity=hit.similarity_score)
            return result.context, records
        finally:
            adapter.reset()

    def save_preference(self, strategy, owner, text, *, live_enabled=False) -> int:
        state = self.conversation(strategy, owner)
        if strategy not in MANAGED or not live_enabled:
            raise ValueError("Select a managed strategy and enable live Azure actions before saving")
        text = text.strip()
        if not text:
            raise ValueError("Enter a preference to save")
        state.timings = []
        if strategy == "foundry_memory":
            scope = self.foundry_scope(owner)
            with FoundryMemoryClient.from_env() as client:
                update = client.update(scope, text, previous_update_id=state.saved_update)
                state.saved_update = update.body["update_id"]
                state.timings.append(_timing("Foundry memory processing", update.latency_ms, update.usage))
                self._inspect_foundry(client, state, scope)
        else:
            asyncio.run(self._cosmos_memory(state, owner, text, save=True))
        return len(state.inventory)

    def _inspect_foundry(self, client, state, scope):
        inventory = client.list_items(scope)
        state.timings.append(_timing("Foundry inventory", inventory.latency_ms, inventory.usage))
        state.inventory = [_record(item) for item in inventory.items(scope)]

    def _foundry_context(self, state, owner):
        scope = self.foundry_scope(owner)
        with FoundryMemoryClient.from_env() as client:
            result = client.search(scope)
            state.timings.append(_timing("Foundry retrieval", result.latency_ms, result.usage))
            self._inspect_foundry(client, state, scope)
            state.context = [_record(item) for item in result.items(scope)]
            return result.excerpts(scope)

    async def _cosmos_memory(self, state, owner, text, *, save=False):
        async with toolkit_client(CosmosMemorySettings.from_env(), self.tenant) as (sdk, _):
            await sdk.connect_cosmos()
            memory = CosmosMemory(sdk, self.tenant)
            started = perf_counter()
            if save:
                await memory.save(owner, state.thread, text)
                state.timings.append(_timing("Cosmos memory processing", _elapsed(started)))
            else:
                results = await memory.retrieve(owner, text)
                state.timings.append(_timing("Cosmos retrieval", _elapsed(started)))
            started = perf_counter()
            inventory = await memory.inspect(owner)
            state.timings.append(_timing("Cosmos inventory", _elapsed(started)))
        state.inventory = [_record(item) for item in inventory]
        if save:
            return ()
        state.context = [_record(item) for item in results]
        # Linked facts can fall outside the ranking. Give the generator their conflict evidence too.
        context = list(memory.excerpts(results))
        ranked_ids = {item["id"] for item in results}
        for item in results:
            for linked in item.get("conflicts_with") or ():
                if linked["id"] not in ranked_ids:
                    context.append(MemoryExcerpt(text=f"Conflicting fact: {linked['content']}"))
                    ranked_ids.add(linked["id"])
        return tuple(context)

    def send(self, strategy, owner, text, *, live_enabled=False, azure_answers=False) -> Turn:
        state = self.conversation(strategy, owner)
        if (strategy in MANAGED or azure_answers) and not live_enabled:
            raise ValueError("Enable live Azure actions before sending")
        state.context = []
        state.timings = []
        query = Query(user_id=owner, session_id=state.thread, position=len(state.history) + 1, text=text)
        if strategy == "foundry_memory":
            context = self._foundry_context(state, owner)
        elif strategy == "cosmos_memory":
            context = asyncio.run(self._cosmos_memory(state, owner, text))
        else:
            started = perf_counter()
            context, state.context = self._local_context(strategy, owner, query, state)
            state.timings.append(_timing("Local context build and retrieval", _elapsed(started)))

        request = ModelInput(query=query, context=context, system_instructions=SYSTEM, seed=42)
        started = perf_counter()
        usage = None
        if azure_answers:
            limits = ExecutionLimits(max_requests=1, max_generation_tokens=512, max_retries=0)
            deployment = AzureDeployment.from_env("generation")
            runtime = ProviderRuntime(limits)
            try:
                with create_client(deployment, limits.timeout_seconds) as client:
                    output = AzureGeneration(
                        deployment, GenerationConfig(profile="minimal"), runtime, client
                    ).generate(request)
            except ProviderFailure:
                if not runtime.attempts:
                    raise
                attempt = runtime.attempts[-1]
                state.timings.append(_timing("Azure OpenAI answer failed", attempt.latency_ms, attempt.usage.model_dump()))
                raise AnswerGenerationError(attempt, deployment.api_key) from None
            usage = runtime.attempts[0].usage.model_dump()
            answer = output.answer if output.provider_outcome == "answered" else f"Azure OpenAI: {output.provider_outcome}."
        else:
            answer = StubModel().generate(request).answer
        state.timings.append(_timing("Azure OpenAI answer" if azure_answers else "Offline answer", _elapsed(started), usage))
        turn = Turn(id=uuid4().hex, user_id=owner, session_id=state.thread, position=query.position,
                    user_message=Message(role="user", content=text),
                    assistant_message=Message(role="assistant", content=answer))
        state.turns.append(turn)
        if strategy in {"full_history", "vector_memory"}:
            state.history.append(turn)
            state.inventory = [_turn_record(turn) for turn in state.history]
        return turn

    def reset(self, strategy, owner, *, confirmed=False, live_enabled=False) -> None:
        self.conversation(strategy, owner)  # Validate the selection before deriving any scope.
        if not confirmed or (strategy in MANAGED and not live_enabled):
            raise ValueError("Confirm the reset and enable Azure actions for managed memory")
        if strategy == "foundry_memory":
            scope = self.foundry_scope(owner)
            with FoundryMemoryClient.from_env() as client:
                receipt = client.reset_scope(scope)
                if receipt.body.get("scope") != scope:
                    raise FoundryMemoryError("Foundry reset did not confirm the requested scope")
                if receipt.body.get("deleted") is not True:
                    inventory = client.list_items(scope)
                    if inventory.items(scope) or inventory.body.get("has_more") is not False:
                        raise FoundryMemoryError("Foundry reset could not confirm an empty demo scope")
        elif strategy == "cosmos_memory":
            asyncio.run(self._reset_cosmos(owner))
        self._conversations[(strategy, owner)] = Conversation()

    async def _reset_cosmos(self, owner):
        from azure.cosmos.aio import CosmosClient

        settings = CosmosMemorySettings.from_env()
        async with toolkit_client(settings, self.tenant) as (sdk, credential):
            await sdk.connect_cosmos()
            async with CosmosClient(settings.endpoint, credential=credential) as cosmos:
                await cleanup_owner(cosmos.get_database_client(settings.database), self.tenant, owner)

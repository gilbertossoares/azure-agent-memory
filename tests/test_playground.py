from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from memory_lab import playground
from memory_lab.foundry_memory import FoundryMemoryError, MemoryResponse
from memory_lab.playground import Playground

QUESTION = "What is my preferred Python web framework?"


@pytest.mark.parametrize(("strategy", "remembered"), [
    ("no_memory", False), ("full_history", False), ("vector_memory", True),
])
def test_local_strategy_scope_and_new_conversation(strategy, remembered):
    lab = Playground()
    for _ in range(6):
        lab.send(strategy, "reader-a", "My preferred Python web framework is Flask.")
    lab.new_conversation(strategy, "reader-a")
    assert not lab.conversation(strategy, "reader-a").turns
    answer = lab.send(strategy, "reader-a", QUESTION).assistant_message.content
    assert (answer == "Flask") is remembered
    assert len(lab.conversation(strategy, "reader-a").context) == (5 if remembered else 0)
    assert lab.send(strategy, "reader-b", QUESTION).assistant_message.content == "Unknown."
    with pytest.raises(ValueError, match="Confirm"):
        lab.reset(strategy, "reader-a")
    lab.reset(strategy, "reader-a", confirmed=True)
    assert not lab.conversation(strategy, "reader-a").history
    assert len(lab.conversation(strategy, "reader-b").turns) == 1


def test_foundry_calls_and_cleanup_use_only_owned_scope(monkeypatch):
    lab = Playground()
    other_lab = Playground()
    scope = lab.foundry_scope("reader-a")
    assert scope != other_lab.foundry_scope("reader-a")
    memory = {"memory_id": "fixture-id", "scope": scope, "kind": "user_profile",
              "content": "My preferred Python web framework is Flask."}
    client = Mock()
    client.update.return_value = MemoryResponse({"update_id": "first"}, 1.5, "request")
    client.search.return_value = MemoryResponse({"memories": [{"memory_item": memory}]}, 2, "request")
    client.list_items.return_value = MemoryResponse({"data": [memory]}, 3, "request")
    client.reset_scope.return_value = MemoryResponse({"scope": scope, "deleted": True}, 1, "request")
    monkeypatch.setattr(playground.FoundryMemoryClient, "from_env", lambda: nullcontext(client))

    with pytest.raises(ValueError, match="Enable live"):
        lab.send("foundry_memory", "reader-a", QUESTION)
    with pytest.raises(ValueError, match="synthetic user"):
        lab.reset("foundry_memory", "arbitrary-operator-scope", confirmed=True, live_enabled=True)
    with pytest.raises(ValueError, match="Confirm"):
        lab.reset("foundry_memory", "reader-a", confirmed=True)
    client.reset_scope.assert_not_called()
    client.search.assert_not_called()
    client.update.assert_not_called()

    with pytest.raises(ValueError, match="enable live"):
        lab.save_preference("foundry_memory", "reader-a", memory["content"])
    assert lab.save_preference("foundry_memory", "reader-a", memory["content"], live_enabled=True) == 1
    state = lab.conversation("foundry_memory", "reader-a")
    assert state.inventory[0]["memory_id"] == "fixture-id"
    assert not state.turns
    client.search.assert_not_called()
    lab.new_conversation("foundry_memory", "reader-a")
    lab.send("foundry_memory", "reader-a", QUESTION, live_enabled=True)
    client.update.assert_called_once_with(scope, memory["content"], previous_update_id=None)
    assert lab.conversation("foundry_memory", "reader-a").context[0]["memory_id"] == "fixture-id"
    assert lab.conversation("foundry_memory", "reader-a").saved_update == "first"

    client.reset_scope.return_value = MemoryResponse({"scope": "different-owner", "deleted": True}, 1, "request")
    with pytest.raises(FoundryMemoryError, match="requested scope"):
        lab.reset("foundry_memory", "reader-a", confirmed=True, live_enabled=True)
    client.reset_scope.return_value = MemoryResponse({"scope": scope, "deleted": True}, 1, "request")
    lab.reset("foundry_memory", "reader-a", confirmed=True, live_enabled=True)
    client.reset_scope.assert_called_with(scope)
    assert not lab.conversation("foundry_memory", "reader-a").inventory


@pytest.mark.parametrize("open_during_update", [False, True])
def test_streamlit_foundry_save_refreshes_memory_before_any_chat(monkeypatch, open_during_update):
    streamlit = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("FOUNDRY_PROJECT_ENDPOINT", "https://lab.services.ai.azure.com/api/projects/blog")
    monkeypatch.setenv("FOUNDRY_MEMORY_STORE_NAME", "blog")
    monkeypatch.setenv("FOUNDRY_AUTH_MODE", "azure-cli")
    preference = "My favorite food is sushi."
    client = Mock()
    client.update.return_value = MemoryResponse({"update_id": "saved"}, 1, None)
    client.list_items.side_effect = lambda scope: MemoryResponse(
        {"data": [{"memory_id": "food", "scope": scope, "content": preference}]}, 1, None
    )
    monkeypatch.setattr(playground.FoundryMemoryClient, "from_env", lambda: nullcontext(client))

    path = Path(__file__).parents[1] / "app/streamlit_app.py"
    app = streamlit.AppTest.from_file(str(path), default_timeout=15).run()
    lab = app.session_state.lab
    scope = lab.foundry_scope("reader-a")
    previous_update_id = None
    if open_during_update:
        # An already open tab can retain the class instance from before Save preference existed.
        previous_class = type("PreviousPlayground", (), {
            "conversation": Playground.conversation,
            "foundry_scope": Playground.foundry_scope,
        })
        previous_lab = previous_class()
        vars(previous_lab).update(vars(lab))
        previous_update_id = "original-update"
        previous_lab.conversation("foundry_memory", "reader-a").saved_update = previous_update_id
        app.session_state.lab = previous_lab

    app.selectbox[0].select("foundry_memory").run()
    assert next(button for button in app.button if button.label == "Save preference").disabled
    next(box for box in app.checkbox if box.label == "Allow live Azure actions").check().run()
    assert not client.mock_calls
    app.text_input[0].set_value(preference)
    next(button for button in app.button if button.label == "Save preference").click().run()
    assert not app.exception
    assert not app.chat_message
    assert not app.error, [message.value for message in app.error]
    assert any("Processing completed" in message.value for message in app.success)
    assert any(preference in message.value for message in app.markdown)
    assert app.session_state.lab.foundry_scope("reader-a") == scope
    client.update.assert_called_once_with(scope, preference, previous_update_id=previous_update_id)
    client.list_items.assert_called_once_with(scope)
    client.search.assert_not_called()


def test_streamlit_starts_offline_and_renders_both_pages(monkeypatch):
    streamlit = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("FOUNDRY_PROJECT_ENDPOINT", raising=False)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected provider access from Streamlit")

    monkeypatch.setattr(playground.FoundryMemoryClient, "from_env", unexpected)
    monkeypatch.setattr(playground, "create_client", unexpected)
    monkeypatch.setattr(playground, "toolkit_client", unexpected)
    path = Path(__file__).parents[1] / "app/streamlit_app.py"
    app = streamlit.AppTest.from_file(str(path), default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "Memory Playground"
    assert not app.chat_input[0].disabled
    app.chat_input[0].set_value(QUESTION).run()
    assert len(app.chat_message) == 2
    app.selectbox[0].select("foundry_memory").run()
    assert app.chat_input[0].disabled
    assert any("FOUNDRY_PROJECT_ENDPOINT" in warning.value for warning in app.warning)
    app.sidebar.radio[0].set_value("Experiment Comparison").run()
    assert not app.exception
    assert app.title[0].value == "Experiment Comparison"
    assert len(app.table) >= 1
    assert not app.metric
    assert any("Two active facts" in element.value for element in app.markdown)
    assert any("FastAPI as their Python web framework instead of Flask" in item.value for item in app.markdown)
    assert any("preferred web framework is Flask" in item.value for item in app.markdown)


def test_cosmos_reset_requires_live_confirmation_and_a_synthetic_owner(monkeypatch):
    lab = Playground()
    reset_owner = AsyncMock()
    monkeypatch.setattr(lab, "_reset_cosmos", reset_owner)
    for owner, confirmation, live in (
        ("reader-a", False, True), ("reader-a", True, False), ("external-owner", True, True),
    ):
        with pytest.raises(ValueError):
            lab.reset("cosmos_memory", owner, confirmed=confirmation, live_enabled=live)
    reset_owner.assert_not_awaited()
    lab.reset("cosmos_memory", "reader-a", confirmed=True, live_enabled=True)
    reset_owner.assert_awaited_once_with("reader-a")


def test_cosmos_save_refreshes_only_the_selected_owner(monkeypatch):
    lab = Playground()
    owner = "reader-a"
    preference = "My preferred Python web framework is FastAPI."
    sdk = AsyncMock()
    sdk.get_memories.return_value = [
        {"id": "fact", "type": "fact", "content": preference, "tenant_id": lab.tenant, "user_id": owner}
    ]

    @asynccontextmanager
    async def local_toolkit(_settings, tenant):
        assert tenant == lab.tenant
        yield sdk, None

    monkeypatch.setattr(playground.CosmosMemorySettings, "from_env", lambda: None)
    monkeypatch.setattr(playground, "toolkit_client", local_toolkit)
    assert lab.save_preference("cosmos_memory", owner, preference, live_enabled=True) == 1
    state = lab.conversation("cosmos_memory", owner)
    sdk.upsert_memory.assert_awaited_once_with(user_id=owner, thread_id=state.thread, role="user", content=preference)
    sdk.process_now.assert_awaited_once_with(user_id=owner, thread_id=state.thread)
    sdk.get_memories.assert_awaited_once_with(user_id=owner, include_superseded=True)
    sdk.search_cosmos.assert_not_awaited()
    assert state.inventory[0]["content"] == preference


def test_azure_answer_failure_shows_safe_diagnostics_without_retry(monkeypatch):
    import httpx2 as httpx

    from test_azure_providers import mock_client

    streamlit = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("AZURE_OPENAI_AUTH_MODE", "api-key")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-6.2-sol")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_ENDPOINT", "https://lab-resource.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_CHAT_API_KEY", "private-test-key")
    calls = []

    def respond(request):
        calls.append(request.url.path)
        return httpx.Response(
            401, headers={"x-request-id": "fixture-request-id"},
            json={"error": {"code": "Unauthorized", "message": "credential private-test-key rejected"}},
        )

    monkeypatch.setattr(playground, "create_client", lambda *_: mock_client(respond))
    path = Path(__file__).parents[1] / "app/streamlit_app.py"
    app = streamlit.AppTest.from_file(str(path), default_timeout=15).run()
    next(box for box in app.checkbox if box.label == "Allow live Azure actions").check().run()
    next(box for box in app.checkbox if box.label == "Use Azure OpenAI for answers").check().run()
    assert not calls
    app.chat_input[0].set_value("Hello").run()
    assert not app.exception
    assert calls == ["/openai/v1/chat/completions"]
    assert any("HTTP 401" in error.value for error in app.error)
    diagnostics = " ".join(code.value for code in app.code)
    assert "Unauthorized" in diagnostics and "fixture-request-id" in diagnostics
    assert "https://lab-resource.openai.azure.com/openai/v1/" in diagnostics
    assert "Authentication: api-key" in diagnostics and "Key variable: AZURE_OPENAI_CHAT_API_KEY" in diagnostics
    assert "private-test-key" not in diagnostics

"""Two-page, local-first blog playground."""

import streamlit as st

from memory_lab.foundry_memory import FoundryMemoryError
from memory_lab.playground import (
    MANAGED, STRATEGIES, USERS, AnswerGenerationError, Playground, answer_configuration, configuration_errors,
)

ARCHITECTURE = [
    ("No Memory", "Empty context", "Conversation shown in UI only", "Clear transcript"),
    ("Full History", "Prior user and assistant turns", "Current conversation", "Clear transcript and turns"),
    ("FAISS Vector Memory", "Top five historical turns", "Current browser session across conversations", "Clear local turns"),
    ("Foundry Memory", "Managed user profile or summary items", "Foundry store, per synthetic scope", "Reset the selected scope"),
    ("Cosmos DB Agent Memory Toolkit", "Derived facts and linked conflicts", "Cosmos DB, per tenant and owner", "Delete items in the selected owner partition"),
]


def _display_rows(rows):
    if rows:
        st.table([{key: "Unavailable" if value is None else str(value) for key, value in row.items()} for row in rows])


def _display_records(records):
    for record in records:
        with st.container(border=True):
            label = "Historical turn" if "user" in record else record.get("kind", record.get("type", "Memory"))
            if "rank" in record:
                label = f"Rank {record['rank']} · {label}"
            st.markdown(f"**{label}**")
            if "user" in record:
                st.write(record["user"])
                st.caption(f"Assistant: {record['assistant']}")
            else:
                st.write(record["content"])
            for conflict in record.get("conflicts_with") or ():
                st.warning(f"Linked {conflict['kind']} fact: {conflict['content']}")
            with st.expander("Record details"):
                st.json(record, expanded=False)


def _provider_error(error):
    if isinstance(error, AnswerGenerationError):
        status = error.status_code
        suffix = f" (HTTP {status})" if status is not None else ""
        st.error(f"Azure OpenAI could not generate an answer{suffix}.")
        hint = {
            400: "Check the Azure error code and any rejected request parameter below.",
            401: ("Check Azure answer configuration in the sidebar. In API-key mode, the key must "
                  "belong to the same resource as the Azure OpenAI chat endpoint."),
            403: "Check the chat deployment's access policy and your inference permissions.",
            404: "Check that the chat deployment name exists on the configured Azure OpenAI resource.",
            429: "Check the chat deployment's rate limit and available quota.",
        }.get(status, "Check Azure OpenAI connectivity and the details below.")
        st.caption(hint)
        if error.details:
            st.code("\n".join(f"{label}: {value}" for label, value in error.details.items()), language=None)
    elif isinstance(error, FoundryMemoryError):
        st.error(str(error))
    else:
        status = getattr(error, "status_code", getattr(error, "status", None))
        suffix = f", HTTP {status}" if isinstance(status, int) else ""
        st.error(f"The operation failed ({type(error).__name__}{suffix}). Check the selected provider's endpoint, "
                 "deployment, credentials, and permissions. If a save may have completed, inspect memory before resending.")


def playground_page():
    st.title("Memory Playground")
    st.caption("Change a synthetic preference, then inspect the evidence sent to the answer model.")
    lab = st.session_state.lab
    errors = configuration_errors()
    with st.sidebar:
        st.subheader("Playground controls")
        strategy = st.selectbox("Memory strategy", tuple(STRATEGIES),
                                format_func=lambda name: STRATEGIES[name] + (" · setup required" if name in errors else ""))
        owner = st.selectbox("Synthetic user", tuple(USERS), format_func=USERS.__getitem__)
        live = st.checkbox("Allow live Azure actions",
                           help="Selecting this makes no requests. Saving, chatting, or resetting can use Azure.")
        azure = st.checkbox("Use Azure OpenAI for answers", disabled=not live or "generation" in errors)
        azure = azure and live and "generation" not in errors
        st.caption("Azure OpenAI minimal profile" if azure else "Offline stub answer model")
        if live and "generation" in errors:
            st.caption(errors["generation"])
        elif live:
            with st.expander("Azure answer configuration"):
                st.code("\n".join(f"{label}: {value}" for label, value in answer_configuration().items()), language=None)

    state = lab.conversation(strategy, owner)
    ready = strategy not in errors and (strategy not in MANAGED or live)
    chat, details = st.columns([3, 2], gap="large")
    with chat:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(f"{USERS[owner]} · {STRATEGIES[strategy]}")
            if st.button("New conversation", key="new_conversation"):
                lab.new_conversation(strategy, owner)
        if strategy in errors:
            st.warning(errors[strategy])
        elif strategy in MANAGED and not live:
            st.info("Enable live Azure actions to use this configured memory store.")
        elif strategy not in MANAGED and not state.turns:
            st.info("Try: My preferred Python web framework is Flask.")
        if strategy == "vector_memory":
            st.caption("Local lexical embeddings · five ranked turns · chronological context")
        with st.expander("Reset memory"):
            st.write(f"Clear {USERS[owner]}'s memory for {STRATEGIES[strategy]} in this playground session.")
            confirmation = st.checkbox("Confirm reset for this user and strategy",
                                       key=f"confirm-{strategy}-{owner}-{state.thread}")
            if st.button("Reset memory", disabled=not confirmation or not ready):
                try:
                    lab.reset(strategy, owner, confirmed=confirmation, live_enabled=live)
                except Exception as error:
                    _provider_error(error)
                else:
                    st.session_state.reset_notice = f"Reset {USERS[owner]}'s {STRATEGIES[strategy]} memory."
                    st.rerun()
        if notice := st.session_state.pop("reset_notice", None):
            st.success(notice)
        if strategy in MANAGED:
            with st.form(f"save-{strategy}-{owner}", clear_on_submit=True):
                preference = st.text_input("Preference to save", placeholder="My favorite food is sushi.",
                                           disabled=not ready, max_chars=2000)
                st.caption("Save a preference here, then ask about it in chat.")
                save = st.form_submit_button("Save preference", disabled=not ready)
            if save:
                if not preference.strip():
                    st.warning("Enter a preference to save.")
                else:
                    try:
                        with st.spinner("Processing and listing memory…"):
                            count = lab.save_preference(strategy, owner, preference, live_enabled=live)
                    except Exception as error:
                        _provider_error(error)
                        st.caption("If processing already completed, ask a recall question to refresh the inspector.")
                    else:
                        if count:
                            st.success("Processing completed. Open Memory to inspect the records for this user.")
                        else:
                            st.warning("Processing completed. The provider returned no stored records for this user.")
        for turn in state.turns:
            st.chat_message("user").write(turn.user_message.content)
            st.chat_message("assistant").write(turn.assistant_message.content)
        chat_hint = "Ask about a saved preference" if strategy in MANAGED else "Send a synthetic message"
        if text := st.chat_input(chat_hint, disabled=not ready, max_chars=2000):
            if text.strip():
                st.chat_message("user").write(text)
                try:
                    with st.spinner("Preparing evidence and answering…"):
                        lab.send(strategy, owner, text.strip(), live_enabled=live, azure_answers=azure)
                except Exception as error:
                    _provider_error(error)
                else:
                    st.rerun()

    with details:
        st.subheader("Inspect this interaction")
        memory, context, usage = st.tabs(["Memory", "Retrieved context", "Usage & latency"])
        with memory:
            st.caption("Last observed records for this strategy and synthetic user.")
            if strategy == "foundry_memory":
                st.caption("Foundry scope")
                st.code(lab.foundry_scope(owner), language=None)
            if strategy == "cosmos_memory":
                st.caption("Cosmos tenant and partition owner")
                st.code(f"{lab.tenant} / {owner}", language=None)
            if state.inventory:
                _display_records(state.inventory)
            elif strategy in MANAGED:
                st.info("No stored records observed for this scope. Use Save preference to add one.")
            else:
                st.info("No memory records to display.")
        with context:
            st.caption("Evidence retrieved for the most recent chat request. Linked Cosmos facts include conflict metadata.")
            if state.context:
                _display_records(state.context)
            else:
                st.info("No prior evidence was supplied.")
        with usage:
            st.caption("Wall-clock operations and provider-reported usage where available.")
            if state.timings:
                _display_rows(state.timings)
            else:
                st.info("Send a message to measure an interaction.")


def comparison_page():
    st.title("Experiment Comparison")
    st.caption("How the five strategies represent, retrieve, and remove evidence.")

    st.header("From Flask to FastAPI")
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.subheader("Foundry Memory")
        st.markdown("**One updated profile item**")
        st.write("Foundry rewrote the stored preference to say FastAPI replaced Flask. The item kept its ID.")
        st.write("User prefers FastAPI as their Python web framework instead of Flask.")
        st.caption("The next retrieval after deleting the item returned an empty list.")
    with right, st.container(border=True):
        st.subheader("Cosmos DB Agent Memory Toolkit")
        st.markdown("**Two active facts with an explicit conflict**")
        st.write("The Toolkit wrote a FastAPI fact and retained the Flask fact. Each linked to the other as inconsistent.")
        st.write("For new Python projects, the user's preferred web framework is Flask.")
        st.write("The user changed their preferred Python web framework from Flask to FastAPI "
                 "and now prefers FastAPI for new projects.")
        st.caption("After the selected FastAPI fact was deleted, the original Flask fact remained retrievable.")
    st.caption("These are observations from the saved synthetic demos. Each also exercised isolation in one "
               "second user scope. The demos leave behavioral forgetting and storage-level erasure unmeasured.")

    st.header("Where memory lives")
    st.table([dict(zip(("Strategy", "Representation", "Playground scope", "Playground reset"), row))
              for row in ARCHITECTURE])
    st.caption("Full History supplies turns in order. FAISS ranks turns, selects five, and supplies them "
               "chronologically. Both preserve the original text.")

    st.header("Managed processing and storage control")
    st.caption("The configured processing models turn selected messages into durable memory. "
               "The playground supplies retrieved evidence to a separate answer model.")
    _display_rows([
        {"Responsibility": "Extraction and consolidation",
         "Foundry Memory": "Managed processing creates and updates profile items and summaries.",
         "Cosmos DB Toolkit": "Toolkit processing extracts, reconciles, and links derived facts."},
        {"Responsibility": "Retrieval and isolation",
         "Foundry Memory": "Scoped profile lookup through the project Memory Store API.",
         "Cosmos DB Toolkit": "Owner-filtered hybrid retrieval using tenant and user IDs."},
        {"Responsibility": "Storage and operations",
         "Foundry Memory": "Microsoft runs the memory store. The operator configures the store, deployments, identity and scopes.",
         "Cosmos DB Toolkit": "The operator controls Cosmos containers, indexes, model configuration and the Python process."},
        {"Responsibility": "Pipeline customization",
         "Foundry Memory": "Store options control memory types and retention.",
         "Cosmos DB Toolkit": "Public APIs expose processing steps and retrieval options. This app runs the processor in-process."},
        {"Responsibility": "Available observations",
         "Foundry Memory": "Returned items, update status, usage when reported, and deletion receipts.",
         "Cosmos DB Toolkit": "Fact IDs, conflict links, persisted records and delete acknowledgments. Cosmos can report request charges."},
    ])
    st.caption("The earlier smoke test compared local baseline strategies on frozen development cases. "
               "The two managed-memory runs were separate demonstrations with different processing paths. "
               "Their measurements are retained in the repository for research use.")


st.set_page_config(page_title="Azure Agent Memory Lab", page_icon="🧠", layout="wide")
st.sidebar.title("Azure Agent Memory Lab")
page = st.sidebar.radio("Page", ["Memory Playground", "Experiment Comparison"], label_visibility="collapsed")
if page == "Memory Playground":
    st.session_state.lab = Playground.resume(st.session_state.get("lab"))
    playground_page()
else:
    comparison_page()

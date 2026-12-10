# Minimal Microsoft Foundry Memory integration

The [standalone demo](../examples/foundry_memory_demo.py) implements this design with the project's REST API. Use the [README](../README.md#microsoft-foundry-memory-demo) for the current setup and execution commands. The SDK example below documents the original design path.

Use the direct Memory Store API in a standalone Python example. This gives the demo explicit control over when extraction finishes and which stored memories enter the answer context. Feed retrieved text into the existing context-based answer path using `MemoryExcerpt`. Keep Foundry item IDs alongside the excerpts for display. Managed items may summarize several turns, so source turn IDs stay unset unless the service supplies that mapping. The existing research runner and strategy registry are outside this implementation.

## Setup

| Requirement | MVP choice |
| --- | --- |
| Azure resources | An Azure subscription, a Microsoft Foundry project in a [Memory-supported region](https://learn.microsoft.com/azure/ai-foundry/agents/concepts/agent-memory#region-availability), and compatible Azure OpenAI chat and embedding deployments in that project. Microsoft uses `gpt-5.2` and `text-embedding-3-small` as examples. Verify model availability and compatibility in the chosen project before a future live run. |
| Authentication | Use Microsoft Entra ID through `DefaultAzureCredential`. For local development, use an Azure CLI sign-in with a role granting the required project data actions. For a hosted backend, use managed identity. For the project's own model access, Microsoft documents enabling its system-assigned identity and granting it Foundry User on the parent resource. |
| SDK and API | The implemented example uses the project REST endpoint at `https://<account>.services.ai.azure.com/api/projects/<project>` with `api-version=v1` and the `MemoryStores=V1Preview` feature header. The original SDK alternative uses `AIProjectClient.beta.memory_stores` from `azure-ai-projects>=2.3.0`. |
| Store | Create one dedicated demo store outside Streamlit. Use a default definition with explicit chat and embedding deployment names, user-profile extraction enabled, summary and procedural extraction disabled for the first preference demo, and a 24-hour default TTL on a new store. The runtime takes the name of that store as configuration. |

The operation references document OAuth 2.0 for Memory Store calls, and Microsoft's feature matrix lists Agent Service as Entra-only. The existing Azure OpenAI API key belongs to the separate inference path. The minimal direct API path requires no deployed agent or separate Cosmos DB account. [Memory REST operations](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/#memory-stores) · [Authentication matrix](https://learn.microsoft.com/en-us/azure/foundry/concepts/authentication-authorization-foundry#feature-support-matrix)

## Demo flow

1. Use a fresh demo session ID and two synthetic user IDs. Derive each explicit `scope` on the server from the demo session and synthetic user. Keep the same scope across that user's conversational sessions and use a distinct scope for the other user.
2. Submit the preference once with `begin_update_memories` and wait for the poller before enabling the recall check. Display pending or failed state if extraction is unfinished. Keep write calls behind explicit actions so a Streamlit rerun does not ingest the same turn again.
3. In a fresh conversational session, use `search_memories` with the original user scope. Show the items returned and supply their content to the shared answer path. Search the second scope and check that the first user's item is absent. The initial retrieval limit is a small display bound for Foundry.
4. For an explicit **Reset this user's memory** action, call `delete_scope` for the chosen synthetic user. Verify with a fresh search and check that a seeded second scope retains its own memory. Report observed retrieval absence separately from deletion receipt. The preview also documents individual item deletion and an agent tool that handles natural-language remember and forget commands. Scope reset keeps the first demo small. [Memory APIs and deletion](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/memory-usage#use-memories-via-apis)

Record local wall-clock times separately for update and polling, search, deletion, and answer generation. Show returned memory IDs, result count, operation kind, and outcome. The REST schema documents memory-operation usage with embedding and model token fields. Capture those when the selected SDK/API response supplies them, separately from answer-generation usage. Use `null` when a field is absent. The first example can report this locally without adding a tracing stack. [Memory operation usage schema](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/aiproject#memorystoreoperationusage)

## Minimal example for a future authorized run

The example assumes a preconfigured store and Entra credentials. It seeds two synthetic scopes, reads them in independent calls, and resets the first. This snippet has been checked against the documentation and has not been executed against Azure.

```python
import os
from uuid import uuid4

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import MemorySearchOptions
from azure.identity import DefaultAzureCredential


def message(text):
    return {"type": "message", "role": "user", "content": text}


store_name = os.environ["FOUNDRY_MEMORY_STORE_NAME"]
demo_id = uuid4().hex
first_user = f"{demo_id}-reader-a"
second_user = f"{demo_id}-reader-b"

with DefaultAzureCredential() as credential, AIProjectClient(
    endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
    credential=credential,
) as client:
    stores = client.beta.memory_stores

    for scope, preference in (
        (first_user, "I always choose an aisle seat."),
        (second_user, "I always choose a window seat."),
    ):
        stores.begin_update_memories(
            name=store_name, scope=scope, items=[message(preference)], update_delay=0
        ).result()

    def recall(scope):
        result = stores.search_memories(
            name=store_name,
            scope=scope,
            items=[message("Where do I prefer to sit on a flight?")],
            options=MemorySearchOptions(max_memories=3),
        )
        return [(entry.memory_item.memory_id, entry.memory_item.content) for entry in result.memories]

    print("Reader A", recall(first_user))
    print("Reader B", recall(second_user))
    stores.delete_scope(name=store_name, scope=first_user)
    print("Reader A after reset", recall(first_user))
    print("Reader B after A's reset", recall(second_user))
```

The first implementation consists of this example, a small adapter for the demo's context path, and operator setup instructions. One mocked check can verify explicit scoping, the wait-before-search sequence, and targeted scope reset. Validate extraction and deletion behavior on the configured preview service only in a future authorized run.

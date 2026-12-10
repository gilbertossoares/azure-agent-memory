# Azure Cosmos DB Agent Memory Toolkit demo

The standalone demo uses Microsoft's public preview package `azure-cosmos-agent-memory==0.4.1b1`. Its async client connects to existing containers and uses the Toolkit's default in-process processor. Writes call `upsert_memory` and explicitly await `process_now`, with automatic processing cadences disabled. The toolkit runs extraction, reconciliation, and search. Processing runs in the Python process and still calls Azure OpenAI for chat and embeddings. This setup requires no Azure Functions or Durable Functions. [Pinned Toolkit release](https://pypi.org/project/azure-cosmos-agent-memory/0.4.1b1/) · [Toolkit public APIs](https://github.com/AzureCosmosDB/AgentMemoryToolkit/blob/main/Docs/public_api.md)

## Configure Azure

- Use an existing Azure Cosmos DB for NoSQL account and a dedicated demo database, such as `memory_blog`. Use an account that supports vector policies with hierarchical partition keys and enable **Full Text & Hybrid Search for NoSQL API** if your account exposes it as a feature. Current Microsoft guidance says vector search itself is enabled by default. Check the account's support for hierarchical vector search if the Toolkit's container creation is rejected. [Vector search](https://learn.microsoft.com/en-us/azure/cosmos-db/vector-search) · [Indexing policies](https://learn.microsoft.com/en-us/azure/cosmos-db/index-policy)
- For Cosmos Entra access, use your active `az login` session with Cosmos DB **Built-in Data Contributor** data-plane access covering the target database and required metadata. The account-key option requires local authentication to be enabled. Toolkit accepts an endpoint and account key directly. The demo also accepts a standard connection string and extracts its `AccountEndpoint` and `AccountKey`. [Cosmos SDK authentication](https://learn.microsoft.com/en-us/azure/cosmos-db/how-to-python-get-started) · [Cosmos data-plane roles](https://learn.microsoft.com/en-us/azure/cosmos-db/nosql/security/reference-data-plane-roles)
- Use an Azure OpenAI inference endpoint with API-key access to both the `gpt-4.1-mini` and `text-embedding-3-small` deployments. Both deployment names can be aliases. The embedding deployment must support 1,536 dimensions. The SDK defaults to the `2024-12-01-preview` Azure OpenAI API and honors `AZURE_OPENAI_API_VERSION` if set. The demo does not call an answer-generation model. The reusable adapter returns `MemoryExcerpt` values for a separate answer-generation component.

### Install and configure

Run from the repository root.

```sh
uv sync --locked --extra cosmos
az account show --query '{subscription:id,tenant:tenantId}' --output table

export COSMOS_DB_AUTH_MODE=azure-cli
export COSMOS_DB_ENDPOINT='https://<cosmos-account>.documents.azure.com:443/'
export COSMOS_DB_DATABASE='memory_blog'
export COSMOS_MEMORY_OPENAI_ENDPOINT='https://<openai-account>.openai.azure.com'
export COSMOS_MEMORY_CHAT_DEPLOYMENT='gpt-4.1-mini'
export COSMOS_MEMORY_EMBEDDING_DEPLOYMENT='text-embedding-3-small'
export MEMORY_PROCESSOR_OWNER=inprocess
# Load COSMOS_MEMORY_OPENAI_API_KEY into the environment from your secret store.
```

For Cosmos key authentication, set `COSMOS_DB_AUTH_MODE=key` and load `COSMOS_DB_ACCOUNT_KEY` from your secret store with `COSMOS_DB_ENDPOINT` set. For the connection-string variant, set `COSMOS_DB_AUTH_MODE=key`, load `COSMOS_DB_CONNECTION_STRING`, and unset `COSMOS_DB_ENDPOINT` and `COSMOS_DB_ACCOUNT_KEY`. The Azure OpenAI processing key stays separate in all modes.

### Prepare the database and containers if needed

The following are the pinned Toolkit's expected container settings.

| Container | Partition key | Policy |
| --- | --- | --- |
| `memories` | Hierarchical `/tenant_id`, `/user_id` | Derived records, vector and full-text indexes |
| `memories_turns` | Same hierarchical key | Raw turns, vector and full-text indexes |
| `memories_summaries` | Same hierarchical key | Thread and user summaries, vector and full-text indexes. Also use the Toolkit-generated composite index for tenant, user, thread, and descending summary version. |
| `counter` | Same hierarchical key | Processing counters and Toolkit default TTL |
| `leases` | `/id` | Created by the Toolkit setup helper. The in-process demo uses no change-feed leases. |

Use the Toolkit defaults for the searchable containers with `/embedding` as a 1,536-dimensional `float32` vector with cosine distance and a `quantizedFlat` index. The full-text path and index are `/content` with `en-US`. The setup helper also adds its required summary composite index. Existing containers retain their policies, so use a new dedicated database name if you have an earlier toolkit schema.

The demo and its connectivity check never create resources. Run this **separate provisioning command** only if you are authorized to create the database and its containers. Account-key authentication can be used for Toolkit SDK provisioning when local authentication is enabled. Cosmos data-plane RBAC does not grant permission to create databases and containers through SDK data requests. For a keyless account, have an authorized operator provision the above policies through the Azure portal or ARM and then use Cosmos Entra data-plane access for the demo. The example provisions a serverless store; choose the Toolkit's documented throughput setting if your account uses provisioned throughput. [Toolkit infrastructure](https://github.com/AzureCosmosDB/AgentMemoryToolkit/tree/main/infra) · [Cosmos DB RBAC FAQ](https://learn.microsoft.com/en-us/azure/cosmos-db/nosql/security/faq)

```sh
export COSMOS_DB_AUTH_MODE=key
# Load COSMOS_DB_ACCOUNT_KEY for setup and keep COSMOS_DB_ENDPOINT set.
uv run --locked --extra cosmos python - <<'PY'
import asyncio

from memory_lab.cosmos_memory import CosmosMemorySettings, toolkit_client


async def provision():
    async with toolkit_client(CosmosMemorySettings.from_env(), "setup") as (sdk, _):
        await sdk.create_memory_store(embedding_dimensions=1536, throughput_mode="serverless")


asyncio.run(provision())
PY
```

### Check and run

The first command checks connectivity to the existing Cosmos store and its partition topology. It performs no model calls. After it succeeds, the second command explicitly runs the demo, including Azure OpenAI inference, Cosmos item writes, and scoped cleanup.

```sh
export COSMOS_DB_AUTH_MODE=azure-cli
unset COSMOS_DB_ACCOUNT_KEY
uv run --locked --extra cosmos python examples/cosmos_memory_demo.py --check
uv run --locked --extra cosmos python examples/cosmos_memory_demo.py --live
```

Each run generates its own tenant ID and uses two different user partitions. The demo records the IDs and content before and after the Flask-to-FastAPI update, and shows supersession or conflict metadata when the Toolkit returns it. Distinct facts can remain active, so deleting the retrieved FastAPI fact may leave another related fact visible. The post-delete search reports both whether the selected ID returned and whether FastAPI was still mentioned. Final cleanup performs point deletes within the two generated owner partitions and covers turns, memories, summaries and counters. The shared containers and leases remain untouched.

Output includes local wall-clock latency, persisted records and delete acknowledgments. The SDK's high-level memory operations do not return structured token or request-charge totals, so those fields are `null`. For successful cleanup item deletes, the demo reports the sum of request charges if every delete response exposed it. The total excludes inventory queries and other operations.

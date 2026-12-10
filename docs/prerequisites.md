# Prerequisites for the blog playground

Install [Python 3.12](https://www.python.org/downloads/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The dependency manifest is [pyproject.toml](../pyproject.toml) and the resolved versions are in [uv.lock](../uv.lock). The playground extra installs Streamlit. The cosmos extra adds Agent Memory Toolkit 0.4.1b1.

The [local walkthrough](../README.md#run-the-playground) exercises No Memory, Full History and FAISS without Azure credentials.

## Azure resources for live use

Configure only the features you plan to demonstrate. Check model availability and quota in your subscription, and ensure your workstation can reach the endpoints. Private endpoints require the network access and DNS configured for those resources.

| Feature | Resources and deployments | Access |
| --- | --- | --- |
| Azure OpenAI final answers | An Azure OpenAI or Foundry project endpoint with one compatible chat deployment. The playground was exercised with GPT-6 Luna using the Foundry project endpoint. | For the project path, use Entra with Foundry User access. For an Azure OpenAI resource, use Entra with Cognitive Services OpenAI User or a key from that resource. [Foundry access](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-router-reference#authentication) · [Azure OpenAI v1](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle) |
| Microsoft Foundry Memory | A Foundry project in a [supported region](https://learn.microsoft.com/azure/ai-foundry/agents/concepts/agent-memory#region-availability), a Memory Store with user profiles enabled, and compatible chat and embedding deployments. The recorded store used GPT-4.1-mini (2025-04-14) and text-embedding-3-small. | This client uses Entra. Give the operator Foundry User access and configure the project's system-assigned managed identity with Foundry User on the parent resource. Check that the connection can reach any separately hosted processing deployment. [Memory setup and permissions](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/memory-usage#authorization-and-permissions) |
| Cosmos DB Agent Memory Toolkit | A Cosmos DB **for NoSQL** account with a dedicated database and the Toolkit's containers, hierarchical partition keys, and vector/full-text policies. An Azure OpenAI resource with the memory-processing chat and 1,536-dimensional embedding deployments. The recorded setup used GPT-4.1-mini and text-embedding-3-small. | Cosmos data access uses Azure CLI Entra with **Cosmos DB Built-in Data Contributor** or local account authentication. The Toolkit needs an independent Azure OpenAI processing key. [Container and index configuration](cosmos-memory-mvp.md#prepare-the-database-and-containers-if-needed) · [Cosmos data-plane roles](https://learn.microsoft.com/en-us/azure/cosmos-db/reference-data-plane-security#built-in-roles) |

For an empty Azure environment, follow the [Foundry store creation instructions](../README.md#create-a-dedicated-store-if-needed) and the [Cosmos provisioning guide](cosmos-memory-mvp.md#prepare-the-database-and-containers-if-needed). Provisioning and role assignment require separate permissions. The playground connects to existing resources. This workflow requires neither a saved Foundry agent nor Azure Functions.

## Configure and start

Install the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) for local Entra authentication. Run from the project root. Copy the template once, then edit the private `.env`.

```sh
az login
az account show --query '{subscription:id,tenant:tenantId}' --output table
# If needed: az account set --subscription '<subscription-id>'
cp -n .env.example .env
```

| Feature | Environment variables |
| --- | --- |
| Final answers via Foundry | Set `AZURE_OPENAI_CHAT_ENDPOINT` to the raw HTTPS project URL, `AZURE_OPENAI_CHAT_DEPLOYMENT` to your exact deployment name, and `AZURE_OPENAI_AUTH_MODE=entra`. Research embedding settings can stay empty. |
| Final answers via Azure OpenAI resource key | Use the resource endpoint, exact deployment name, and `AZURE_OPENAI_AUTH_MODE=api-key`. Set `AZURE_OPENAI_CHAT_API_KEY` from your private environment. |
| Foundry Memory | Set `FOUNDRY_PROJECT_ENDPOINT`, `FOUNDRY_MEMORY_STORE_NAME`, and `FOUNDRY_AUTH_MODE=azure-cli`. The expected subscription and tenant IDs are optional. |
| Cosmos Memory | Set `COSMOS_DB_ENDPOINT`, `COSMOS_DB_DATABASE`, and `COSMOS_DB_AUTH_MODE=azure-cli`. Fill `COSMOS_MEMORY_OPENAI_ENDPOINT` and `COSMOS_MEMORY_OPENAI_API_KEY`. Change the processing deployment names if they differ from the template. [Account-key and connection-string alternatives](cosmos-memory-mvp.md#install-and-configure) |

Use raw URLs without Markdown formatting. When sourcing `.env`, quote connection strings because they contain shell separators.

```sh
set -a
. ./.env
set +a
uv sync --locked --extra playground --extra cosmos

# Run the check for each managed strategy you configured.
uv run --locked --extra playground --extra cosmos python examples/foundry_memory_demo.py --check
uv run --locked --extra playground --extra cosmos python examples/cosmos_memory_demo.py --check

uv run --locked --extra playground --extra cosmos streamlit run app/streamlit_app.py
```

The checks contact their Azure service and read metadata. To exercise final-answer inference, enable **Allow live Azure actions** and **Use Azure OpenAI for answers** in the playground and submit a synthetic message. The [README walkthrough](../README.md#walk-through-flask-to-fastapi) covers saving, retrieval, isolation and scoped cleanup.

## Verify offline and prepare a public copy

Run `uv run --locked --extra playground --extra cosmos pytest -q` for the regression suite. A first installation needs package downloads. The tests run without Azure access.

Share the source, docs, lockfile, template and synthetic fixtures. Keep private environment files, the virtual environment, Streamlit secrets, raw logs and generated results local. The validation reports and comparison page carry the synthetic observations needed for the article.

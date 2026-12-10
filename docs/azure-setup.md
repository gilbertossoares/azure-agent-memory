# Azure OpenAI setup

## 🔧 Use existing deployments

Phase 3C targets an existing Azure OpenAI resource. The initial choices are GPT-4.1-mini for generation and text-embedding-3-small for embeddings. Use your actual deployment names. Verify the model and deployment type in the resource's region and its available quota. This implementation accepts commercial Azure OpenAI and Foundry resource endpoints. [Region availability](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure-region-availability) · [Quotas and limits](https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits) · [Model and embedding dimensions](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure)

The standard OpenAI Python client uses the Azure `/openai/v1/` base URL. Chat Completions uses a fresh explicit message list and `store=false`. Embeddings use the v1 embedding route. The lockfile pins OpenAI SDK 3.62.2 and Azure Identity 1.27.1, both verified on Python 3.12.3. [Endpoint switching](https://learn.microsoft.com/en-us/azure/foundry-classic/openai/how-to/switching-endpoints) · [API lifecycle](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle) · [Chat Completions](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/chatgpt) · [Embeddings](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/embeddings)

## 🔑 Configure authentication

For Entra ID, use an identity that already has the **Cognitive Services OpenAI User** role or equivalent data-plane access on each resource. The SDK uses Microsoft's `DefaultAzureCredential` and `get_bearer_token_provider` pattern with the `https://ai.azure.com/.default` scope. Local development can use an existing Azure CLI login. If needed, sign in explicitly with `az login --allow-no-subscriptions`. The benchmark does not manage subscriptions or resources. [Microsoft Entra setup](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/embeddings)

```sh
uv sync --locked
export AZURE_OPENAI_ENDPOINT='https://YOUR-RESOURCE.openai.azure.com'
export AZURE_OPENAI_CHAT_DEPLOYMENT='YOUR-CHAT-DEPLOYMENT'
export AZURE_OPENAI_EMBEDDING_DEPLOYMENT='YOUR-EMBEDDING-DEPLOYMENT'
export AZURE_OPENAI_AUTH_MODE=entra
uv run --locked memory-lab providers check --provider azure-openai
```

For separate resources, export `AZURE_OPENAI_CHAT_ENDPOINT` and `AZURE_OPENAI_EMBEDDING_ENDPOINT`. Each takes precedence over the shared endpoint. For explicit key authentication, set `AZURE_OPENAI_AUTH_MODE=api-key` and provide `AZURE_OPENAI_API_KEY` or the role-specific `AZURE_OPENAI_CHAT_API_KEY` and `AZURE_OPENAI_EMBEDDING_API_KEY` through a private environment. Record known deployment revisions with `AZURE_OPENAI_CHAT_MODEL_VERSION` and `AZURE_OPENAI_EMBEDDING_MODEL_VERSION`. The embedding revision is required for persistent caching. The application reads exported variables. You can source a private `.env` with `set -a; . ./.env; set +a`.

The configuration-only check creates no client. Each authorized connectivity probe uses harmless synthetic text and attempts each endpoint once, with zero retries. It reports observed accessibility, response metadata, dimensions and usage.

```sh
uv run --locked memory-lab providers check --provider azure-openai --live
```

See the [development calibration plan](development-calibration-plan.md) for the separately authorized smoke test.

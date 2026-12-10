# Azure Agent Memory Lab

![Azure Agent Memory Lab cover showing one user preference branching into five memory representations](docs/assets/azure-agent-memory-lab-cover.png)

Azure Agent Memory Lab accompanies a technical blog about memory engineering on Azure. The [Streamlit playground](app/streamlit_app.py) lets you change a synthetic preference and inspect how five strategies store, retrieve, or remove the evidence.

## Run the playground

Install Python 3.12 and uv. Follow the [prerequisites checklist](docs/prerequisites.md) for Azure resources, roles, environment variables, and connectivity checks. To start with the local strategies, run the following from the repository root and open `http://localhost:8501`.

```sh
uv sync --locked --extra playground
uv run --locked --extra playground streamlit run app/streamlit_app.py
```

No Azure services are contacted at startup. The first three strategies run offline with a deterministic stub. Experiment Comparison explains the architecture and shows what persisted during the two managed-memory demos. The separate validation reports retain the operation measurements for research. [Foundry validation](docs/foundry-memory-validation.md) · [Cosmos validation](docs/cosmos-memory-validation.md)

| Strategy | What it supplies to the answer model | Memory lifetime in the playground |
| --- | --- | --- |
| No Memory | Current message only | Chat transcript for display |
| Full History | Prior user and assistant turns in order | Current conversation |
| FAISS Vector Memory | Up to five retrieved historical turns | Current browser session across conversations |
| Microsoft Foundry Memory | Managed memory items in one synthetic scope | Foundry memory store |
| Azure Cosmos DB Agent Memory Toolkit | Owner-scoped derived facts and their conflict links | Cosmos DB partitions |

### Configure optional live services

Fill a private copy of [`.env.example`](.env.example) and export it in the shell that starts Streamlit. See the [Azure setup checklist and commands](docs/prerequisites.md). Use existing dedicated stores. To enable the Cosmos strategy, add `--extra cosmos` to both uv commands above.

| Feature | Settings |
| --- | --- |
| Azure OpenAI final answers | `AZURE_OPENAI_CHAT_ENDPOINT` or `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_CHAT_DEPLOYMENT` (e.g. `gpt-6-luna` for the validated Foundry project path), and `AZURE_OPENAI_AUTH_MODE`. For API-key auth, set `AZURE_OPENAI_CHAT_API_KEY` or `AZURE_OPENAI_API_KEY`. |
| Foundry | `FOUNDRY_PROJECT_ENDPOINT`, `FOUNDRY_MEMORY_STORE_NAME`, and `FOUNDRY_AUTH_MODE=azure-cli` or `entra`. Use the dedicated store's processing models. [Foundry setup](#microsoft-foundry-memory-demo) |
| Cosmos DB | `COSMOS_DB_AUTH_MODE`, `COSMOS_DB_ENDPOINT`, `COSMOS_DB_DATABASE`, and the Toolkit processing endpoint, key, chat deployment, and embedding deployment. Account-key and connection-string alternatives are documented separately. [Exact Cosmos environment and topology](docs/cosmos-memory-mvp.md#install-and-configure) |

**Allow live Azure actions** enables the managed strategies. Saving a preference, submitting a chat message, or confirming a remote reset can make requests. **Use Azure OpenAI for answers** enables the 512-token minimal generation profile for the configured chat deployment. Managed processing models stay configured independently. Missing configuration is shown next to the selected strategy.

Entra chat can also use the project's raw `https://<resource>.services.ai.azure.com/api/projects/<project>` URL as `AZURE_OPENAI_CHAT_ENDPOINT`. Set `AZURE_OPENAI_AUTH_MODE=entra` and the exact deployment name listed in that project. The client appends `/openai/v1/` for direct Chat Completions. Saved Foundry agents use a separate Responses API path. [Foundry project endpoints](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses-model-routing#choose-an-endpoint)

### Walk through Flask to FastAPI

1. Select **Reader A** and a strategy. For Foundry or Cosmos, enable live actions, enter `My preferred Python web framework is Flask.` in **Preference to save**, and click **Save preference**. For local strategies, send the statement in chat.
2. Save a second statement, `My preferred Python web framework is FastAPI.` Open **Memory** to inspect the records. Each managed strategy stores data in its own synthetic scope or partition for the current browser session.
3. Select **New conversation** and ask `What is my preferred Python web framework?` in chat. Open **Retrieved context** to see the evidence for that request. Repeat the question with **Reader B** to inspect the separate scope. Full History starts each new conversation empty.
4. Use **Reset memory** with confirmation to clean up the current user and strategy. Repeat for each managed user and strategy you used.

The [Foundry example](examples/foundry_memory_demo.py) and [Cosmos example](examples/cosmos_memory_demo.py) provide standalone lifecycle demonstrations, including direct item deletion. The playground reset acts at the current synthetic scope or owner partition.

### Limits and cleanup

The app binds to loopback by default and is intended for a single local operator with synthetic inputs. The offline stub uses simple text matching. The playground uses lexical FAISS embeddings. The archived smoke run used semantic embeddings. Live operation timings and usage are diagnostics for the current interaction. They do not establish cross-product performance or cost differences.

Reset live demo memory before closing the browser or stopping Streamlit. Browser-session loss removes the app's active scope handles but can leave managed records. The inspectors show the generated scope or tenant and owner while the session is open. Use those identifiers for targeted operator cleanup if needed. Stop Streamlit with **Ctrl+C**. If you created a store or database exclusively for the demo and no longer need it, use the Azure portal to remove that dedicated Foundry store or Cosmos database after checking for other users. Shared resources require their own cleanup plan.

## Microsoft Foundry Memory demo

The demo saves a synthetic Flask preference, waits for extraction, updates it to FastAPI, and checks a second user scope. It lists stored items, attempts direct deletion of the identified FastAPI item, and checks fresh retrieval afterward. It resets only its randomly named demo scopes during cleanup. Output distinguishes the service's deletion receipt, observed retrieval, and behavioral forgetting, which the demo leaves unmeasured. It reports request latency, excerpts, and any provider-reported usage. Missing usage is `null`.

### Authentication and setup

Use a Microsoft Foundry project in a [supported Memory region](https://learn.microsoft.com/azure/ai-foundry/agents/concepts/agent-memory#region-availability) with compatible chat and embedding deployments in the project. Copy the project endpoint from the Foundry portal. The Memory client uses project REST `api-version=v1` and `Foundry-Features: MemoryStores=V1Preview`. In particular, item listing uses `POST /memory_stores/{name}/items:list` with a JSON `scope`, as documented in the v1 operation reference. [REST reference](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/) · [Item list contract](https://ai.azure.com/api-reference/memory-stores/list-memories/)

**This Memory client uses Entra authentication.** Use `azure-cli` to select the locally signed-in Azure CLI identity, or `entra` for the default credential chain, including service principals and managed identities. The Foundry scope is `https://ai.azure.com/.default` (audience `https://ai.azure.com/`). Foundry User is the documented project role. Permissions are enforced per operation. For the project's model calls, Microsoft's Memory setup also calls for its system-assigned identity with Foundry User on the parent Foundry resource. [Azure CLI credential](https://learn.microsoft.com/python/api/azure-identity/azure.identity.azureclicredential) · [Project roles](https://learn.microsoft.com/en-us/azure/foundry/concepts/rbac-foundry#sample-enterprise-rbac-mappings-for-projects) · [Memory permissions](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/memory-usage#authorization-and-permissions)

From the repository root, reuse your Azure CLI sign-in. Use `az account show` to verify the active IDs and `az account set --subscription '<subscription-id>'` if you need to switch. The optional expected IDs below validate the active CLI profile independently of token acquisition. Copy the raw HTTPS project endpoint from Foundry and use the existing store's exact name.

```sh
uv sync --locked
az account show --query '{subscriptionId:id,tenantId:tenantId,state:state}' --output json
export FOUNDRY_PROJECT_ENDPOINT='https://<foundry-resource>.services.ai.azure.com/api/projects/<project>'
export FOUNDRY_MEMORY_STORE_NAME='blog-memory-demo'
export FOUNDRY_AUTH_MODE='azure-cli'
export FOUNDRY_AZURE_SUBSCRIPTION_ID='<subscription-id>'
export FOUNDRY_AZURE_TENANT_ID='<tenant-id>'
uv run --locked python examples/foundry_memory_demo.py --check
```

The preflight reads the project's deployment list and the store's configuration. It verifies that both configured processing deployments appear in the project deployment metadata. If the result is paginated and a name is absent from the first page, the check reports that deployment verification is incomplete. A successful check confirms read access and metadata visibility. Write permissions and actual model processing are exercised only by the separately authorized demo. [Project deployments API](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/deployments-list) · [Read Memory Store API](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/get-memory-store)

After preflight succeeds, run the following to repeat the check and write and delete synthetic memory explicitly.

```sh
uv run --locked python examples/foundry_memory_demo.py --live
```

### Create a dedicated store if needed

Run this separate setup command as an authorized operator after configuring the project and its model deployments. Use your deployment names. The demo script never creates a store.

```sh
export MEMORY_STORE_CHAT_MODEL_DEPLOYMENT_NAME='gpt-5.2'
export MEMORY_STORE_EMBEDDING_MODEL_DEPLOYMENT_NAME='text-embedding-3-small'
FOUNDRY_ACCESS_TOKEN="$(az account get-access-token --resource https://ai.azure.com/ --query accessToken -o tsv)"
curl --fail-with-body --silent --show-error \
  -X POST "${FOUNDRY_PROJECT_ENDPOINT%/}/memory_stores?api-version=v1" \
  -H "Authorization: Bearer $FOUNDRY_ACCESS_TOKEN" \
  -H 'Foundry-Features: MemoryStores=V1Preview' \
  -H 'Content-Type: application/json' \
  --data-binary @- <<EOF
{
  "name": "$FOUNDRY_MEMORY_STORE_NAME",
  "definition": {
    "kind": "default",
    "chat_model": "$MEMORY_STORE_CHAT_MODEL_DEPLOYMENT_NAME",
    "embedding_model": "$MEMORY_STORE_EMBEDDING_MODEL_DEPLOYMENT_NAME",
    "options": {
      "user_profile_enabled": true,
      "chat_summary_enabled": false,
      "procedural_memory_enabled": false,
      "default_ttl_seconds": 86400
    }
  }
}
EOF
unset FOUNDRY_ACCESS_TOKEN
```

Use a dedicated store with the 24-hour retention shown above. If polling times out or scope cleanup fails, the output identifies the synthetic scopes. Inspect the update after it settles and reset only those scopes if needed. [Create store API](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/create-memory-store) · [Scope reset API](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/delete-scope-memories)

### Diagnose a failed memory update

With the same project, store and Azure CLI identity configured, pass the update ID to read the recorded outcome.

```sh
uv run --locked python examples/foundry_memory_demo.py \
  --update-result '<update-id>'
```

This sends a single Get Update Result request and does not submit another update or run cleanup. It displays the terminal status, sanitized provider error, and request ID when available. A false scope deletion receipt does not establish that the scope was absent. In a live demo, cleanup checks the same synthetic scope's item list after such a receipt. An empty complete list is reported as `no_saved_items_observed`. If items remain or the inventory is inconclusive, deletion remains unconfirmed. [Update result API](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/get-update-result) · [Scope deletion response](https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/aiproject#memorystoredeletescoperesponse)

An earlier update returned `ResourceError` with a downstream HTTP 401 on `gpt-6-luna` during memory processing. For this error, inspect the processing deployment's connected Azure OpenAI resource, the connection's authentication mode, and its effective identity. A portal warning disappearing does not verify that a downstream connection credential works. The Memory guide documents giving the project's system-assigned managed identity Foundry User on its parent resource. Azure OpenAI separately documents Cognitive Services OpenAI User as an inference role on a model-hosting resource when using Entra. Check which identity the configured connection actually uses before considering a role change. Recent role assignments may take time to propagate. [Memory permissions](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/memory-usage#authorization-and-permissions) · [Azure OpenAI managed identity and inference roles](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/managed-identity#assign-a-role)

### Optional GPT-6.2 answer

Add `--answer` to generate one reply from the excerpts captured after the preference update. This uses the existing Azure OpenAI Chat Completions provider and its 512-token minimal profile. Azure OpenAI inference authentication is configured separately from Foundry Memory.

```sh
export AZURE_OPENAI_CHAT_ENDPOINT='https://<azure-openai-resource>.openai.azure.com'
export AZURE_OPENAI_CHAT_DEPLOYMENT='gpt-6.2-sol'
export AZURE_OPENAI_AUTH_MODE='api-key'
# Load AZURE_OPENAI_CHAT_API_KEY from your secret manager or private environment.
uv run --locked python examples/foundry_memory_demo.py --live --answer
```

## Azure Cosmos DB Agent Memory demo

The [Cosmos Memory demo](examples/cosmos_memory_demo.py) uses Microsoft's Agent Memory Toolkit in-process to extract, reconcile, retrieve, and delete synthetic preferences. It uses `gpt-4.1-mini` and `text-embedding-3-small` for memory processing. The [setup guide](docs/cosmos-memory-mvp.md) covers the required Azure resources, hierarchical partition keys, vector and full-text policies, authentication, and optional one-time store creation.

After configuring an existing store and the model deployments, run from the repository root.

```sh
uv sync --locked --extra cosmos
uv run --locked --extra cosmos python examples/cosmos_memory_demo.py --check
# Run separately when authorized to write and delete the synthetic Cosmos items.
uv run --locked --extra cosmos python examples/cosmos_memory_demo.py --live
```

The check only connects to the existing Cosmos store. The live demo makes inference calls and cleans up its two generated owner partitions.

## Optional research benchmark

The archived research benchmark retains its frozen datasets, development and held-out split, and evaluation tooling. See the [completed retrieval calibration](docs/phase-3d-retrieval-calibration-results.md) for the provisional FAISS cutoff. These commands are optional for the blog demonstration.

### Dataset commands

```sh
# Rebuild a separate copy and verify V1 reproducibility.
uv run --locked memory-lab generate --config configs/dataset.toml --output /tmp/memory-lab-v1.json
cmp datasets/synthetic-v1.json /tmp/memory-lab-v1.json
# Inspect one holdout or include the history that would be replayed.
uv run --locked memory-lab inspect --case case-001
uv run --locked memory-lab inspect --case case-001 --history-size 10
# Generate and validate a separate fixture.
uv run --locked memory-lab generate --seed 73 --history-sizes 10 50 --output /tmp/memory-lab-seed73.json
uv run --locked memory-lab validate /tmp/memory-lab-seed73.json
# Show all options.
uv run --locked memory-lab --help
uv run --locked memory-lab generate --help
uv run --locked memory-lab inspect --help
uv run --locked memory-lab validate --help
```

The V1 regression fixture uses seed 42. It contains 10 fictional users, 30 sessions, and 60 held-out cases covering recall, updates, explicit forgetting, user isolation, relevance and abstention, and memory poisoning. Each case can be replayed with 10, 50, or 200 historical user–assistant turns. Custom V1 fixtures accept unique, increasing sizes from 10 through 200. With `--config`, explicit CLI options override corresponding TOML values. Commands that read a dataset accept an optional path and default to `datasets/synthetic-v1.json`.

Case inspection includes evaluation labels. Memory implementations should consume `Dataset.replay(case_id, size)` for ingestion and `EvaluationCase.query` for the held-out request.

### V2 development and evaluation

```sh
uv run --locked memory-lab generate --config configs/dataset-v2-dev.toml
uv run --locked memory-lab generate --config configs/dataset-v2-eval.toml
uv run --locked memory-lab validate --dataset datasets/synthetic-v2-dev.json
uv run --locked memory-lab validate --dataset datasets/synthetic-v2-eval.json
uv run --locked memory-lab dataset report --dataset datasets/synthetic-v2-dev.json
uv run --locked memory-lab dataset compare-splits
uv run --locked memory-lab benchmark --dataset datasets/synthetic-v2-dev.json --adapter vector-memory --history-size all --top-k 5 --limit 6
```

Development has 60 cases. The structurally validated held-out split has 120. Both have variable evidence placement, alternative sufficient groups, and explicit evidence taxonomy. V2 offline benchmarking skips generation and reports retrieval and context metrics. Hold-out execution requires `--allow-held-out`; the [split policy](docs/evaluation-split-policy.md) reserves it for a frozen empirical configuration, with structural validation permitted in development. See the [dataset design](docs/dataset-v2-design.md), [validation](docs/dataset-v2-validation.md) and [Phase 3B results](docs/phase-3b-results.md).

### Azure OpenAI calibration

Azure generation and semantic embeddings are independently selectable. See [Azure setup](docs/azure-setup.md), [provider settings](docs/provider-configuration.md), [cost accounting](docs/cost-accounting.md), and the [calibration plan](docs/development-calibration-plan.md). Configuration checks and dry runs are offline by default.

```sh
uv run --locked memory-lab providers check --provider azure-openai
uv run --locked memory-lab benchmark --dataset datasets/synthetic-v2-dev.json --adapter all-baselines \
  --model azure-openai --embedding-provider azure-openai --history-size 10 --top-k 5 --limit 6 --dry-run
```

Explicit flags authorize Azure call paths. The held-out split remains outside the Phase 3C external execution path. See [Phase 3C verification](docs/phase-3c-results.md).

### Run the V1 local controls

```sh
# Vector smoke test with one case per category
uv run --locked memory-lab benchmark --adapter vector-memory --model stub --history-size 10 --top-k 5 --limit 6
# Vector-only grid with 180 primary trials
uv run --locked memory-lab benchmark --adapter vector-memory --model stub --history-size all --top-k 5
# Three native baselines with 540 primary trials
uv run --locked memory-lab benchmark --adapter all-baselines --model stub --history-size all --top-k 5
# Original two-baseline experiment with 360 primary trials
uv run --locked memory-lab benchmark --adapter phase2-baselines --model stub --history-size all
# Sweep K=1,3,5,10,20 and reuse the compatible vector-only run named here
uv run --locked memory-lab benchmark --adapter vector-memory --model stub --history-size all --top-k-sweep --reuse-run <vector_run_id>
uv run --locked memory-lab results summarize --run-id <run_id>
```

Each run writes `manifest.json`, `trials.jsonl`, `summary.json`, and `metrics.csv` under `results/runs/<run_id>/`. The CLI prints the run ID and path. Use `--results-dir` to change the location. A sweep has 900 primary rows. Without `--reuse-run`, it executes all 900. With it, the source rows retain their original trial and run IDs and the manifest records their origin.

Use repeatable `--case`, `--category`, or `--history-size` options to narrow a run. Configure `--repetitions`, `--seed`, or `--context-budget-turns` when needed. Vector Memory defaults to K=5, a 1024-dimensional lexical representation configurable with `--embedding-dimensions`, and a 200-turn context budget. It records the entire ranking at the requested cutoff, then takes the highest-ranked turns that fit the budget and presents them chronologically. Full History records an unsupported trial if the querying user's complete history exceeds its budget. Use `--dataset` and optional `--dataset-sha256` to run an alternate fixture.

The fixture checksum ledger pins all three canonical datasets. Default-path generation is a no-op when the fixture matches and refuses to overwrite a changed copy. Use `--output` for variants and regeneration checks.

Vector representations are synthetic lexical features. Token estimates are synthetic whitespace counts, timings are measured locally, and monetary estimates are null. See the [experiment protocol](docs/experiment-protocol.md) for scoring and coverage rules and the [Phase 3A report](docs/phase-3a-results.md) for observed results.

## 🧱 Project layout

| Path | Contents |
| --- | --- |
| `src/memory_lab/` | Schemas, dataset tools, baseline adapters, embeddings, model stub, retrieval scoring, runner and reporting |
| `configs/` and `datasets/` | Reference generator configuration and synthetic fixture |
| `tests/` | Offline unit and integration tests for datasets, scoring, isolation, telemetry and results |
| `docs/` | [Experiment protocol](docs/experiment-protocol.md), [architecture](docs/architecture.md) and [progress](docs/progress.md) |
| `experiments/` and `results/` | Experiment definitions and generated run artifacts |
| `app/` | Streamlit blog playground |
| `examples/` | Standalone Foundry and Cosmos Memory demonstrations |
| `infra/` | Reserved for infrastructure examples |

## 📄 License

[MIT](LICENSE)

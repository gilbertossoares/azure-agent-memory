# Provider configuration

## 🧩 Independent provider selection

| Choice | Behavior |
| --- | --- |
| `--model stub` | Original deterministic V1 model. On V2 the default skips generation |
| `--model retrieval-only` | Assemble and score retrieval context without generation |
| `--model azure-openai` | Use the common prompts and strategy history in stateless Azure Chat Completions |
| `--embedding-provider lexical` | Original normalized lexical vectors. This remains the default |
| `--embedding-provider azure-openai` | Azure semantic vectors for FAISS. The default dimension is 1536. Use `--embedding-dimensions` for a deployment-supported dimension |

The native strategies provide their existing context. All Azure generation trials in a run use the same system prompt, temperature, completion allowance and optional provider seed. The default temperature is zero and the default completion allowance is 64 tokens. `--omit-temperature` supports deployments that omit the parameter. Enable `--provider-seed` only if the deployment supports it. Temperature zero and a seed leave generation nondeterministic. [Chat Completions reference](https://learn.microsoft.com/en-us/azure/foundry/reference/rest/chat-create-chat-completion)

Use `--system-prompt FILE` to supply the common UTF-8 prompt. The manifest stores its digest. Keep its output instructions compatible with the scorer's short-value contract. Relevant metadata includes requested deployment, returned model, response and request IDs when available, finish reason, token details, attempt latency and sanitized status. Credentials and raw provider error bodies stay outside the artifacts.

## ⚙️ Azure generation profiles

Select `--generation-profile minimal` explicitly for the verified GPT-6.2-sol request shape. It sends Chat Completions with `max_completion_tokens=512` and omits `temperature`, `top_p`, `seed`, `reasoning_effort` and `store` by default. The default `conventional` profile preserves `temperature=0`, `store=false` and a 64-token cap. Both commands accept the same generation overrides and record the resolved profile. Choose a profile by deployment capability. The application does not change deployments or infer a fallback.

The connectivity check sends just the user message “Reply only with OK.” The benchmark keeps the existing system prompt and strategy-specific context, so a successful connectivity check verifies only the minimal probe. Each completion still uses an explicit, stateless message list. A 400 is surfaced without parameter changes or automatic retries.

Provider records retain sanitized HTTP status, Azure error code, parameter, inner error code and request ID. Error messages are kept only when they match recognized parameter diagnostics. Other messages are redacted because the service can echo request values. Usage records include optional reasoning tokens and the supported Azure latency checkpoint fields. These provider fields stay separate from the lab's independently measured end-to-end latency.

## 🗄️ Embedding cache

The cache is disabled by default. Enable an exact SQLite cache with `--embedding-cache .cache/azure-embeddings.sqlite` and set the operator-verified `AZURE_OPENAI_EMBEDDING_MODEL_VERSION`. Change the revision or cache path after a deployment upgrade. Keys cover exact UTF-8 text digest, endpoint, provider, deployment, revision, dimensions, normalization and cache format. The cache stores keyed vector bytes and a checksum. Corrupt or incompatible rows behave as misses. Invalid and failed vectors are never added. `--no-embedding-cache` explicitly selects the default.

Azure accepts single inputs and batched inputs up to the configured `--embedding-batch-size` (default 32, at most 2,048). The provider restores input order from returned indexes and validates dimensions, finite values, float32 conversion and L2 normalization. Native FAISS ingestion still calls the provider once per turn or query. Azure also enforces deployment-specific token and dimension limits. [Azure quotas and limits](https://learn.microsoft.com/en-us/azure/foundry/openai/quotas-limits)

The manifest records cache policy and starting row count. Results separate logical embedding operations, remote attempts, hits and misses. A run starting with an empty cache can become mixed on a later trial. Report measured indexing and embedding time with the cache counts. FAISS indexes and transcripts remain scoped to user and trial.

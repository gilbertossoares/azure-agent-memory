# Cost accounting and execution limits

## 💰 Price measurements

The per-attempt ledger records each submitted Azure inference request, its retry index, latency, observed usage, and a cost estimate when rates and usage are available. Unknown usage and cost remain null. Cache-only embedding operations use zero remote tokens. Missing usage on a submitted attempt makes the corresponding run total unknown, with observation counts to show coverage.

The dry plan estimates the cold workload before retries separately from the run's estimated expenditure based on observed usage. Neither estimate constitutes an invoice. Estimated uncached logical usage is undefined for mixed or retried workloads where request costs cannot be attributed defensibly.

A pricing file is optional. Use prices verified for the deployment, region, deployment type and effective date. These synthetic example rates are format placeholders.

```toml
version = 1
provider = "azure-openai"
currency = "USD"
effective_date = 2000-01-01
source = "Replace with the operator's verified pricing source"

[generation]
deployment = "example-chat"
model = "example-chat-model"
region = "example-region"
deployment_type = "example-type"
input_per_million = "0"
cached_input_per_million = "0"
output_per_million = "0"

[embedding]
deployment = "example-embedding"
model = "example-embedding-model"
region = "example-region"
deployment_type = "example-type"
input_per_million = "0"
```

Use `--pricing PATH` with optional `--max-estimated-cost AMOUNT` in the declared currency. The standard USD field is populated only for USD rates. When a cached input rate is supplied and the cached token count is missing, the estimate is unknown. Omit the cached rate only when a single input rate applies.

## 🛑 Budget behavior

| Limit | Default |
| --- | ---: |
| Primary trials | 18 |
| Azure inference requests including retries | 400 |
| Generation output allowance across requests | 4,000 tokens |
| Embedding input reservation | 100,000 estimated tokens |
| SDK request timeout | 30 seconds |
| Retries per request | 1 |
| Concurrent requests | 1 |
| Estimated monetary limit | Unset |

The scheduler reserves requested completion tokens and estimated embedding input tokens from UTF-8 byte lengths. Reported usage reconciles reservations. Attempts without usage retain them. Monetary reservations use local input estimates and conservatively choose rates. Identity/token acquisition and SDK HTTP phases are separate from inference-attempt metering. The limits control scheduling and do not guarantee Azure billing totals.

SDK automatic retries are disabled. The runner bounds exponential backoff on timeouts, connection failures, HTTP 408 and 429, and server errors. A retry hint beyond the local backoff window stops that request's retry sequence. When a budget is exhausted or a run is interrupted, scheduling stops. Completed rows, the active unfinished trial if present, the request ledger, and the final status are saved.

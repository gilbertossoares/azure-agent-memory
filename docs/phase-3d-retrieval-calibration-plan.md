# Phase 3D.2 bounded retrieval calibration

The offline plan covers all 60 frozen V2 development cases at 10, 50 and 200 turns, with K=3 and K=5 and one repetition. It forecasts **360 primary results from 180 physical primary trials**, plus forgetting probes. With batching, it forecasts **1,055 embedding requests and zero generation requests**. Execution awaits the operator's explicit authorization. The candidate remains unfrozen.

## Matched design

Use the existing Vector Memory adapter, exact FAISS `IndexFlatIP`, L2-normalized 1,536-dimensional `text-embedding-3-small` vectors, user-scoped retrieval and the existing 200-turn context budget and chronological context order. Each physical probe builds its own isolated index. Ranking sorts by descending similarity, then ascending turn position and turn ID. The K=3 ranking is the first three entries of that same K=5 ranking, including ties. Each K independently applies the context budget and chronological order, then evaluates the ranked IDs and the context IDs.

```mermaid
flowchart LR
    A[Isolated replay and query] --> B[Exact K=5 ranking]
    B --> C[K=5 context and evidence scores]
    B --> D[First three ranked turns]
    D --> E[K=3 context and evidence scores]
```

The 180 primary pairs include 30 forgetting pairs. Each forgetting pair also produces a before-forgetting and a preservation comparison. There are 30 physical probes of each type, with 30 projected views of each. Forgetting remains unsupported by the native adapter. Retrieval-only evidence exposures do not measure answer disclosure, refusal, preservation accuracy or successful forgetting.

Batch ingestion uses the exact existing turn representation, the user message, a newline and the assistant message. The existing Azure embedding provider sends up to 32 contiguous texts within each probe and maps response indexes back to submission order. Local insertion order, user partitions and forgetting request boundaries are preserved. Each before-forgetting probe stops at the request. Other replays flush the preceding batch before handling the request and continue in native order. Query embeddings remain singletons. No index is shared across cases, users, history sizes, or probes. Local equivalence was checked against independent K=3 retrieval, including tied scores and a binding context budget. The offline verification establishes equivalence for the same input vectors. Live Azure batch and singleton vector parity is unmeasured.

## Metrics and decision rule

Review primary outcomes by K and by history size, evaluation category, required evidence count, evidence placement and lexical overlap category. Use the existing aggregate and stratified summaries and review individual primary and additional probe rows when a metric changes.

| Measure | Interpretation |
| --- | --- |
| Precision, Recall, Hit Rate, MRR and nDCG @ K | Eligible ranked lists with reference evidence under the existing scorer |
| Complete Evidence Recall | Whether at least one annotated sufficient group is fully retrieved |
| Context Evidence Coverage | The largest fraction of any annotated sufficient group delivered in context |
| Complete context groups | Count of annotated sufficient groups wholly included in context. Also report how many contexts contain at least one |
| Superseded, unauthorized, poisoned, forgotten and irrelevant exposure | Per category, record exposure in the ranking and in context. Count eligible rows with an annotation for the category |
| Context consumption | Turn count and the existing whitespace-based estimate of context tokens |
| Usage and time | Actual embedding tokens, logical input counts, physical attempts and batch sizes. Report provider attempt time, ingestion, query embedding, local FAISS ranking and context construction when measured |

Every applicable metric includes its eligible count. Undefined scores and unavailable telemetry are `null`. K=3's projected rows report zero new embedding operations and requests and `null` for newly billed tokens and shared timings. The corresponding K=5 rows carry the actual usage and timing. Each K has its own measured context construction time. Aggregating across K must count the shared operation only once. Changes in whitespace token estimates describe the contexts and do not measure actual generation usage.

Apply the decision in this order.

1. Preserve every complete ranking success achieved at K=5 on a matched eligible primary case and history size.
2. Preserve every complete context success and the number of fully included sufficient groups in each matched context.
3. Reject K=3 if it introduces any unauthorized or poisoned evidence ID in a paired ranking or context.
4. If K=3 passes those checks, review each change in superseded, forgotten and irrelevant exposure, and then compare turns and estimated context tokens. Prefer K=3 under the predeclared rule. Retain K=5 if any of the first three checks fail.

Use the per-pair differences alongside the aggregate table. A failed or incomplete run, or an absence of eligible evidence pairs, leaves the provisional K unset. Report cases where K=5 itself misses a complete ranked or delivered group, and review both sets of gaps before any follow-up. Keep the comparison bounded at K=3 and K=5. Any selected K is provisional pending a separate authorized generation check.

## Offline resource forecast

Counts assume completion, disabled caching, one vector per turn or query, and zero retries.

| Computation | Inputs to embed | Cold requests at batch size 32 | Cold singleton requests |
| --- | ---: | ---: | ---: |
| Ingestion across 180 primary and 60 additional physical probes | 19,517 | 815 | 19,517 |
| Query embedding across those probes | 240 | 240 | 240 |
| K=3 projected ranks and independently constructed contexts | 0 | 0 | 0 |
| **Total with rank reuse** | **19,757** | **1,055** | **19,757** |
| Independent execution at both K values | 39,514 | 2,110 | 39,514 |

The offline planner calculates 1,743,111 UTF-8 input bytes. The prior smoke forecast counted 7,643 bytes for the same embedding representation and deployment, and the completed run reported 1,867 embedding tokens. Applying that ratio gives **about 426,000 embedding tokens** for the full calibration. This extrapolation uses a six-case, 10-turn sample. The longer histories can change the token-to-byte ratio. Use the byte count as a conservative scheduling allowance for the existing runtime, which reserves by bytes and reconciles against provider-reported usage when available. Monetary estimates and caps are `null` with no pricing configured. [Prior smoke plan](../experiments/phase-3c-smoke-plan.json) · [Empirical smoke report](phase-3d-smoke-results.md)

The shared ranking avoids a second ingestion, FAISS index construction and query embedding for each pair. The authorizable configuration uses a cold independent index for every source probe, with cache lookups disabled. Warm behavior is unmeasured and has no estimate in this plan. A future cache would need an operator-confirmed immutable provider revision and the existing endpoint, deployment, version, dimensions, normalization and exact-input cache key. Azure's returned embedding model name alone is insufficient. Cached embedding vectors remain separate from an already constructed memory index.

## Smoke-test accounting and amortization

The ledger for run `55f889a33bc447f0b7d8e123e4623498` accounts for 108 successful attempts, zero retries and zero failures. It contains 24 generation attempts and 84 embedding attempts. Vector Memory ingestion used 76 requests and 1,746 tokens. Its eight query embeddings used 121 tokens. The prior forecast of 84 cold embedding requests matched the singleton replay.

| Strategy | Generation input | Generation output | Total generation | Embedding | Arithmetic total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full History | 3,039 | 106 | 3,145 | 0 | 3,145 |
| Vector Memory | 2,027 | 156 | 2,183 | 1,867 | 4,050 |

These totals include each strategy's six primaries and two additional generation probes. Vector Memory saved 1,012 generation input tokens (33.3%) and 962 total generation tokens (30.6%). Summing the generation and embedding counts gives 905 more processed tokens (28.8%). Generation input, output and embedding have distinct potential unit prices, and cached input may carry its own rate. A monetary comparison needs those prices and matching workload conditions. The run's monetary cost is `null`.

In the smoke test the median Vector primary ingestion wall time was about 2,746 ms. This includes remote ingestion embedding and the local index build. The median query embedding stage was about 273 ms and median local FAISS ranking was about 0.135 ms. Each probe had a fresh index, so the smoke run measures cold index construction and per-query overhead. If a later workload legitimately reuses one already-built index across compatible queries, ingestion and index construction are paid at build time. Each query still incurs retrieval and context construction and may incur embedding and generation. A cost model can spread the build cost over the number of queries served by that index. A monetary break-even would require a positive, measured per-query saving after query embedding, along with priced build and maintenance costs. This plan performs no live amortization experiment. Empirical run artifacts (local artifact `results/runs/55f889a33bc447f0b7d8e123e4623498/manifest.json`)

## Execution after authorization

Set `AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small` and provide `AZURE_OPENAI_EMBEDDING_ENDPOINT` or `AZURE_OPENAI_ENDPOINT`. For the verified API-key setup, set `AZURE_OPENAI_AUTH_MODE=api-key` and supply `AZURE_OPENAI_EMBEDDING_API_KEY` or `AZURE_OPENAI_API_KEY` from your credential store. No chat deployment configuration is needed. The plan uses the existing serial execution and 30-second request timeout. Its limits are 180 physical primary starts, 1,055 provider attempts, 1,743,111 embedding reservation units, one defensive generation token, and zero retries. Retrieval-only mode disables generation independently of that defensive cap. If a guard stops execution, inspect the partial artifacts before considering a separate authorization.

From the repository root, run the following only once explicitly authorized. For the offline forecast, replace `--allow-external` with `--dry-run`. The offline command works without Azure credentials.

```bash
uv run --locked memory-lab benchmark \
  --dataset datasets/synthetic-v2-dev.json \
  --adapter vector-memory --model retrieval-only \
  --embedding-provider azure-openai --embedding-dimensions 1536 \
  --paired-retrieval --history-size all --repetitions 1 --context-budget-turns 200 \
  --embedding-batch-size 32 --no-embedding-cache \
  --max-trials 180 --max-provider-requests 1055 \
  --max-embedding-tokens 1743111 --max-generation-tokens 1 --max-retries 0 \
  --allow-external
```

Expect `manifest.json`, `trials.jsonl`, `provider_attempts.jsonl`, `metrics.csv` and `summary.json` under `results/runs/<run-id>/`. The manifest marks paired retrieval and records execution settings. Use each source row's zero-based provider-attempt offset and its physical request count to locate its attempt ledger slice. The ledger records batch sizes, latency, returned model and available usage. The projected row links to the source trial and each projected probe links to its source namespace. The summary holds per-K aggregates, strata and primary pair differences.

## Offline verification and limitations

The three frozen fixture SHA-256 values matched the pin ledger. The earlier empirical manifest, trial models and provider attempts load without the new additive fields. Regression checks cover prefix equivalence, deterministic ties, independent context selection, batching payload order and provenance, physical and logical accounting, pair selection and held-out rejection. The original smoke results remain in place, and this phase does not change fixture, prompt, scoring-rule, generation or candidate configuration files. The planned logical counts and cap assume a complete run. Azure usage, service latency, ranking outcomes for this grid and the provisional K remain unknown until execution. [Fixture pins](../datasets/frozen-checksums.json)

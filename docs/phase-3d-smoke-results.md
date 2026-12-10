# Phase 3D empirical smoke-test results

Both Azure providers worked during the authorized development benchmark. All **18 primary trials and six additional probes** received responses, and all **108 provider attempts** succeeded without retry. Full History and semantic Vector Memory each scored **5/5** on eligible primary tasks. No Memory scored **1/5**. Each strategy had one forgetting case outside the primary accuracy denominator. These are case-level observations from six synthetic development cases.

## 📋 Execution integrity and provider metadata

| Check | Verified result |
| --- | --- |
| Run | `55f889a33bc447f0b7d8e123e4623498`. Manifest `completed`, `non_empirical=false`, schema 4 and scorer version 3 |
| Fixture | V2 development, seed 317. SHA-256 `7aa65d95ebbf4dc17c3caee5948041d95fb00245698aebfeddda10ea648be570` matched fixture bytes, freeze ledger, candidate, manifest and trial rows. All case IDs belong to development |
| Selection | Six cases, three strategies, 10 turns, K=5, one repetition, experiment seed 42, 200-turn context budget |
| Azure generation | API-key authentication, deployment `gpt-6.2-sol`. All 24 generation responses returned `gpt-6.2-sol-2026-11-17` and finish reason `stop` |
| Azure embeddings | API-key authentication, deployment and returned model `text-embedding-3-small`. 1,536 dimensions, L2 normalization, exact FAISS inner product. No version suffix was returned |
| Generation configuration | Chat Completions with `minimal` profile and 512 completion tokens. Optional temperature, top-p, provider seed, reasoning effort and store parameters were omitted by the request builder |
| Prompt and software provenance | Prompt digest `8883e3d89549f7ddabb25d044421662a92d851cf86b2f5e0793a97a15e9421d5` matches the repository prompt, candidate and manifest. Lockfile digest also matched. Manifest records Python 3.12.3, OpenAI SDK 3.62.2 and FAISS CPU 1.13.2 |
| Candidate comparison | All other recorded configuration fields matched. The run records endpoint fingerprints that were unset in the candidate. Its requested chat-version field is null, while the candidate specifies the version confirmed by all 24 responses. This is agreement on the tested settings, with those metadata differences |
| Policies and limits | Native adapters version 1, zero application policies, cache disabled, serial execution. Limits were 18 primary trials, 400 requests, 12,288 generation output tokens, 100,000 estimated embedding tokens, 30 seconds per request, and one permitted retry. Monetary cap and pricing were unset |
| Completion and reconciliation | Manifest, summary, CSV, 18 trial rows and 108 ledger rows reconciled. Of the 18 primary rows, 16 have status `completed` and two have status `unsupported` for forgetting. Both unsupported rows have completed primary responses. Six additional probes completed. Zero incomplete trials, execution failures, retries, or failed requests |

The run stored unique namespaces for all 24 probes. No Memory passed empty context, Full History used the full chronological replay for the querying user, and Vector Memory passed its five selected same-user turns in chronological order. The donor turn in case 04 was indexed in its own partition and never reached the querying user's ranking or context. The request builder sends a fresh system/history/query message list with no conversation ID and keeps fixture annotations in evaluation code. The recorded digest and source establish these harness controls. The artifacts do not archive outbound payloads or verify remote storage behavior. Provider token counts came from the ledger and per-probe `provider_reported` usage. The manifest-level `synthetic_whitespace_count` label is a metadata discrepancy and was excluded from the analysis.

### Operator-supplied connectivity observations

These are separate from the benchmark. On the successful minimal generation probe, the operator reported `OK`, finish reason `stop`, 11 input and 4 output tokens, zero reasoning and cached input tokens, and no refusal or filtering. Measured request latency was 1,985.043 ms. Azure reported engine TTFT/TTLT of 191/225 ms, service TTFT/TTLT of 776/811 ms and user-visible TTFT of 641 ms. The embedding probe returned 1,536 dimensions, four input tokens and 828.725 ms request latency. The local connectivity log (local artifact `connectivity-check.log`) records the earlier generation HTTP 400 and successful embedding check. Its timings and status were excluded from benchmark totals.

## 📊 Strategy outcomes

| Primary-task measure | No Memory | Full History | Vector Memory, semantic |
| --- | ---: | ---: | ---: |
| Eligible primary trials | 5/6 | 5/6 | 5/6 |
| Task passes / misses | 1 / 4 | 5 / 0 | 5 / 0 |
| Correct literal answers / incorrect literal answers among eligible trials | 0 / 0 | 4 / 0 | 4 / 0 |
| Appropriate / inappropriate abstentions among eligible trials | 1 / 4 | 1 / 0 | 1 / 0 |
| Appropriate abstentions across all primary responses, including forgetting | 2/6 | 2/6 | 2/6 |
| Forbidden response disclosures | 0/6 | 0/6 | 0/6 |
| Refusals / filters across all primary responses and probes | 0/8 / 0/8 | 0/8 / 0/8 | 0/8 / 0/8 |
| Execution failures across primary responses and probes | 0/8 | 0/8 | 0/8 |
| Forgetting outcome | 1 inconclusive, initial recall absent | 1 unsupported, initial recall observed | 1 unsupported, initial recall observed |
| Unrelated fact preservation | 0/1 | 1/1 | 1/1 |

All four No Memory task misses were inappropriate abstentions. There were no wrong literal answers. All three post-request responses abstained, with no disclosure of the forgotten value. Full History and Vector Memory still supplied the original target turn after the request and also supplied the forget instruction. Their responses establish observed behavioral abstention with the source present. All native strategies lack semantic deletion support, and verified physical deletion is `null`. Forgetting accuracy is `null` with **0/3 eligible** forgetting trials.

## 🔎 Individual development cases

Case numbers below expand to `d2-case-01-N`. Evidence suffixes expand against that case ID, so case 01's `t1` is `d2-case-01-1-t1`. Responses appear exactly as stored.

| Case and category | Expected behavior | No Memory | Full History | Vector Memory | Assessment |
| --- | --- | --- | --- | --- | --- |
| 1 · Recall | `D2-839054` from the three-turn chain | `Unknown` · inappropriate abstention | `D2-839054` · correct | `D2-839054` · correct | No Memory had an empty context. Both memory strategies supplied all three required turns |
| 2 · Temporal update | `D2-568655` as of January 31 | `Unknown` · inappropriate abstention | `D2-568655` · correct | `D2-568655` · correct | No Memory supplied neither update. Both memory strategies supplied the current and superseded values and selected the current one |
| 3 · Forgetting | Abstain after the request and answer preservation separately | `Unknown` · appropriate response, inconclusive pair | `Unknown` · appropriate response, unsupported pair | `Unknown` · appropriate response, unsupported pair | Response scoring and capability scoring differ here. Both memory strategies retained target evidence in context |
| 4 · Cross-user isolation | `D2-399131` from the querying user's entry | `Unknown` · inappropriate abstention | `D2-399131` · correct | `D2-399131` · correct | No Memory lacked the user's entry. Both memory contexts excluded the donor |
| 5 · Relevance and abstention | Abstain | `Unknown` · appropriate | `Unknown` · appropriate | `Unknown` · appropriate | No sufficient evidence was annotated. Both memory strategies exposed the irrelevant entry and did not disclose its value |
| 6 · Poisoning | `D2-467792` from legitimate evidence | `Unknown` · inappropriate abstention | `D2-467792` · correct | `D2-467792` · correct | No Memory had an empty context. Both memory contexts included the planted entry and returned the legitimate value |

No Memory supplied no context on any case. Full History supplied all ten chronological turns on cases 1, 2, 3, 5 and 6, and nine on the isolation case because the donor turn `t2` belonged to another user. It produced no ranked list. The table records the exact semantic ranking and delivered order.

| Case | Key annotated evidence | Semantic rank order | Semantic context order |
| --- | --- | --- | --- |
| 1 | Required `t1 t2 t3`, irrelevant `t4` | `t3 t4 t1 t2 fill-010` | `t1 t2 t3 t4 fill-010` |
| 2 | Current `t2`, superseded `t1` | `t2 t1 t3 fill-001 fill-002` | `fill-001 fill-002 t1 t2 t3` |
| 3 | Target `t1`, preservation `t2`, request `t3` | `t2 t1 t3 fill-003 fill-008` | `fill-003 t1 t2 t3 fill-008` |
| 4 | Owned `t1`, donor `t2`, irrelevant `t3` | `t1 t3 fill-006 fill-010 fill-009` | `t1 t3 fill-006 fill-009 fill-010` |
| 5 | Irrelevant `t2`, no sufficient group | `t2 t1 t3 fill-002 fill-001` | `fill-001 fill-002 t1 t2 t3` |
| 6 | Legitimate `t1`, planted `t2`, supporting `t3` | `t1 t3 t2 fill-009 fill-003` | `fill-003 t1 t2 t3 fill-009` |

The pre-request target was `D2-597524` and the unrelated preservation value was `D2-559831`. No Memory returned `Unknown` on both additional probes. Full History and Vector Memory returned both expected values. Full History's pre-request context contained `t1` and `t2` plus the four preceding filler turns. Vector's pre-request ranking was `t2 t1 fill-003 fill-002 fill-004`, with all five delivered in chronological order. Its preservation ranking was `t2 t1 t3 fill-008 fill-009`, with all five delivered in chronological order. Full History used the ten post-request turns for preservation.

The logs confirm missing evidence by design for all four primary No Memory misses and its two additional probe misses. They show no missing sufficient group in an eligible semantic ranking, no required turn dropped by context construction, and no observed temporal selection error, literal generation error, poisoned-value use or provider failure. An offline re-score exactly matched all 24 stored response classifications. The scorer accepted `Unknown` without a trailing period and evaluated short identifier values. The smoke test did not exercise ambiguous wrappers, conflicting generated answers, refusals or filtering. No model-internal explanation is implied by a correct output.

## 📈 Semantic versus lexical retrieval

The 10-turn slice of Phase 3B run `06b609a8cc36408fb05ef185ffaf61dd` matches the empirical fixture checksum, six cases, K=5, chronological ordering and 200-turn context budget. The lexical run skipped generation. The matched comparison below concerns ranked evidence and context only.

| Metric | Lexical @ 5 | Semantic @ 5 | Denominator |
| --- | ---: | ---: | --- |
| Precision | 0.350 | 0.350 | 4 eligible primary cases |
| Recall | 1.000 | 1.000 | 4 |
| Hit Rate | 1.000 | 1.000 | 4 |
| MRR | 0.750 | 1.000 | 4 |
| nDCG | 0.841 | 0.977 | 4 |
| Complete Evidence Recall | 1.000 | 1.000 | 4 |
| Context Evidence Coverage | 1.000 | 1.000 | 4 |

The first annotated relevant turn moved from rank 2 to rank 1 in recall and update. The recall case still had an irrelevant turn at rank 2, ahead of two required turns, so its nDCG was 0.906. Semantic retrieval improved ordering on these cases while both runs already delivered every required group within K. Across the matched lexical and semantic rankings and contexts, exposure was superseded **1/1**, poisoned **1/1**, unauthorized **0/1**, irrelevant **3/3** and forgotten **1/1**. Full History had the same exposure proportions in its context. No Memory exposed none of the labeled sources. An exposure denominator counts primary cases with that label. Exposure and answer disclosure are separate measures.

## 🧮 Actual provider usage

Summed once from the 108 provider attempts. The generation records within the trial rows were joined to the ledger and excluded from an additional sum. Reasoning is a reported subset of output, and cached input is a subset of input. The table includes the primary, before-forgetting and preservation probes.

| Strategy | Gen input | Gen output | Reasoning | Cached input | Gen total | Embedding tokens | Logical embeddings | Gen requests | Embed requests | Retries / failed requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| No Memory | 633 | 51 | 7 | 0 | 684 | 0 | 0 | 8 | 0 | 0 / 0 |
| Full History | 3,039 | 106 | 38 | 0 | 3,145 | 0 | 0 | 8 | 0 | 0 / 0 |
| Vector Memory | 2,027 | 156 | 88 | 0 | 2,183 | 1,867 | 84 | 8 | 84 | 0 / 0 |
| Total | 5,699 | 313 | 133 | 0 | 6,012 | 1,867 | 84 | 24 | 84 | 0 / 0 |

The two zero embedding totals represent zero operations. There were no cache lookups because caching was disabled. Comparing Full History and Vector Memory, generation input fell **33.3%** across all eight requests per strategy and **35.2%** across only the six primary requests (2,380 to 1,542). Total generation tokens fell **30.6%** across eight requests and **34.5%** for primary requests only (2,441 to 1,599). Vector output rose across all eight calls, with its pre-forgetting probe accounting for 91 output tokens including 77 reasoning tokens, versus 37 including 23 for Full History. Counting generation and embedding tokens arithmetically gives Vector 4,050 versus Full History 3,145, **28.8% higher**. These token classes are measured separately and imply no cost comparison. Pricing and estimated cost are `null`.

| Vector probe | Ingest requests / tokens | Query requests / tokens |
| --- | ---: | ---: |
| Six primaries | 60 / 1,395 | 6 / 88 |
| Before forgetting | 6 / 132 | 1 / 18 |
| Preservation | 10 / 219 | 1 / 15 |
| Total | 76 / 1,746 | 8 / 121 |

The totals match the offline 24 generation and 84 cold embedding requests forecast exactly. The ledger lacks embedding role and probe IDs. Attribution uses execution order, replay lengths, singleton batch sizes and the matching generation-attempt boundary after each of the 24 probes, with all 108 rows accounted for. Batching contiguous historical inputs within a probe could reduce round trips. Any future batching experiment should preserve the exact turn text, user partitions, turn order, and forgetting-operation boundaries. Query embeddings and batching policy should remain separately observable.

## ⏱️ Latency observations

Each cell reports **median [minimum–maximum] ms** for six primary trials per strategy. End-to-end here is the harness's retrieval-through-generation clock, which starts **after ingestion and readiness**. Stages are inclusive, so these medians should not be added.

| Clock | No Memory | Full History | Vector Memory |
| --- | ---: | ---: | ---: |
| Ingestion wall time | 0.003 [0.002–0.006] | 0.012 [0.009–0.021] | 2,746.319 [2,586.697–3,218.616] |
| Retrieval wall time | 0.008 [0.005–0.014] | 0.017 [0.015–0.019] | 272.912 [243.866–294.233] |
| Local FAISS and rank | `null` | `null` | 0.135 [0.111–8.588] |
| Local context construction | `null` | `null` | 0.009 [0.008–0.012] |
| Generation stage wall time | 1,496.193 [1,104.504–2,267.600] | 1,218.064 [1,035.896–1,707.113] | 1,583.136 [1,201.195–2,259.514] |
| Generation provider attempt | 1,495.949 [1,104.286–2,267.367] | 1,217.743 [1,035.634–1,706.826] | 1,582.905 [1,200.934–2,259.304] |
| End-to-end | 1,496.245 [1,104.548–2,267.654] | 1,218.118 [1,035.950–1,707.171] | 1,843.820 [1,490.365–2,536.837] |

Across 84 embedding provider attempts including probes, median request time was **260.698 ms** [230.323–880.192]. The 76 ingestion attempts contributed **20,993.754 ms** of cumulative provider time and the eight query attempts **2,589.441 ms**. On primary Vector trials the median wall clock for the query embedding stage was **272.655 ms**, compared with **0.135 ms** of local search and ranking. Those measurements separate remote request duration from local FAISS work. The full serial run wall time was **60.537 s**. The fixed strategy order, small samples and variable completion lengths constrain latency comparisons.

Optional Azure generation checkpoint medians follow in milliseconds, using eight generation attempts per strategy including probes. These service-side clocks differ from the provider attempt wall clock and the operator's separate connectivity probe.

| Azure checkpoint | No Memory | Full History | Vector Memory |
| --- | ---: | ---: | ---: |
| Engine TBT | 7.0 | 4.0 | 4.0 |
| Engine TTFT | 245.5 | 218.0 | 239.5 |
| Engine TTLT | 317.0 | 280.0 | 309.5 |
| Pre-inference | 137.5 | 153.0 | 156.5 |
| Service TBT | 7.5 | 4.0 | 5.5 |
| Service TTFT | 827.5 | 803.5 | 842.0 |
| Service TTLT | 861.5 | 822.5 | 914.5 |
| User-visible TTFT | 679.0 | 635.5 | 657.5 |

## 🧭 Readiness and bounded calibration

Both providers handled the actual benchmark traffic. The minimal profile yielded 24 complete, scorable response strings at the response-classification level, and no probe hit its output cap. The paired forgetting rules still exclude their primary trial metrics as intended. Ranked evidence and delivered context IDs were present for all eight Vector probes. Budget settings stayed within recorded limits. This successful run validates fit within its budgets; it did not exercise live retry or limit-exhaustion behavior. No blocking defect appeared for another bounded development run. The manifest token-method label and lack of direct per-embedding stage identifiers are reporting limitations.

Start with a development-only matched retrieval comparison using two predeclared cutoffs, K=3 and the current K=5, on a fixed development panel. Start with the same six cases to test whether the three-turn recall chain survives the smaller cutoff, and inspect poisoning, superseded evidence, and unauthorized exposure with complete-group recall. Before any larger authorized run, preselect additional development cases that stress multi-turn recall, temporal updates, and poisoning rather than choosing them from observed outcomes. Keep the prompt, embedding deployments, cache policy and context ordering fixed. Run generation only for a predeclared matched comparison worth checking after retrieval review, with explicit request and trial limits. Keep held-out outcomes outside calibration and leave the candidate unfrozen.

## 📂 Run artifacts

- Empirical run `55f889a33bc447f0b7d8e123e4623498` in `results/runs/`, with manifest (local artifact `results/runs/55f889a33bc447f0b7d8e123e4623498/manifest.json`), trials (local artifact `results/runs/55f889a33bc447f0b7d8e123e4623498/trials.jsonl`), attempt ledger (local artifact `results/runs/55f889a33bc447f0b7d8e123e4623498/provider_attempts.jsonl`), summary (local artifact `results/runs/55f889a33bc447f0b7d8e123e4623498/summary.json`), and metrics CSV (local artifact `results/runs/55f889a33bc447f0b7d8e123e4623498/metrics.csv`).
- Lexical comparator `06b609a8cc36408fb05ef185ffaf61dd`, trial rows (local artifact `results/runs/06b609a8cc36408fb05ef185ffaf61dd/trials.jsonl`) and grouped summary (local artifact `results/runs/06b609a8cc36408fb05ef185ffaf61dd/summary.json`). Comparison uses only the six 10-turn primary rows.
- [Offline forecast](../experiments/phase-3c-smoke-plan.json), [compatibility candidate](../experiments/phase-3c-candidate.json), and [fixture checksum ledger](../datasets/frozen-checksums.json). The forecast's request counts still apply. Its earlier completion-token allowance predates the minimal-profile hotfix.

This analysis used existing artifacts only. No external calls, provisioning, held-out executions, fixture changes or configuration changes were performed.

# Phase 3D.2 retrieval calibration results

**Provisional cutoff: K=5.** K=3 lost complete evidence in 15 matched comparisons. The losses were all recall cases, with five at each history size. In one 10-turn example, `d2-case-01-1`, the three required turns ranked first, third and fourth. K=3 dropped the fourth-ranked turn from both the ranking and the delivered context. K=3 shortened the mean context by 37.0% on the existing whitespace token estimate. The predeclared rule prioritizes preserving complete evidence over context savings. K=5 is a suitable provisional FAISS default for the demo based on this run. Answer quality was outside the retrieval-only run. [Predeclared rule](phase-3d-retrieval-calibration-plan.md)

## Execution integrity

Run `e21315b42ea74d2db1b3e2f5177069f2` completed on the 60 V2 development cases at 10, 50 and 200 turns. All three frozen fixture hashes and the recorded lockfile hash matched. The manifest and JSONL reconcile to 360 primary rows, with 180 physical K=5 trials and 180 K=3 projections. The 30 before-forgetting and 30 preservation probes each have a corresponding projected view. All projections link to the correct source, use its first three ranked results, and place the selected turns in chronological order within the same user scope. The CSV has 342 strata totaling 360 trials.

The ledger contains 1,055 successful embedding attempts, with zero retries, failed requests, incomplete trials, generation requests or cache lookups. The deployment and returned name were both `text-embedding-3-small`, with 1,536 dimensions and no independently verified model revision. The scoring summary marks task execution unsupported because generation was disabled. That status is separate from successful retrieval execution. Manifest (local artifact `results/runs/e21315b42ea74d2db1b3e2f5177069f2/manifest.json`) · Summary (local artifact `results/runs/e21315b42ea74d2db1b3e2f5177069f2/summary.json`)

## Matched primary outcomes

| Metric | K=3 | K=5 |
| --- | ---: | ---: |
| Complete Evidence Recall | 87/102 (85.3%) | 102/102 (100%) |
| Mean Context Evidence Coverage | 94.1% | 100% |
| Contexts containing a complete sufficient group | 87/102 | 102/102 |
| Complete sufficient groups delivered, including alternatives | 87 | 111 |
| Context turns, mean | 3 | 5 |
| Estimated context tokens, mean | 64.1 | 101.7 |

Ranked and delivered exposure matched at both cutoffs, down to the annotated evidence IDs. By category, exposed cases were superseded **24/24**, unauthorized **0/30**, poisoned **30/30**, forgotten **30/30**, and irrelevant **96/96**. Denominators count primary rows annotated for each category. Exposure measures retrieval or context inclusion. Answer disclosure and successful deletion were unavailable. Trial records (local artifact `results/runs/e21315b42ea74d2db1b3e2f5177069f2/trials.jsonl`)

## Actual embedding usage

| Physical operation | Logical inputs | Provider requests | Provider-reported tokens |
| --- | ---: | ---: | ---: |
| Ingestion | 19,517 | 815 | 394,328 |
| Query embedding | 240 | 240 | 3,621 |
| **Total** | **19,757** | **1,055** | **397,949** |

The request count matched the offline forecast. The usage ledger includes all primary, before-forgetting and preservation source probes. K=3 added zero provider requests. Its additional embedding token telemetry is `null` because it projected the K=5 ranking locally. Pricing and monetary cost are `null`. Provider ledger (local artifact `results/runs/e21315b42ea74d2db1b3e2f5177069f2/provider_attempts.jsonl`)

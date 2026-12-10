# Phase 3A infrastructure validation

## 🔍 Phase 2 audit

All 55 existing tests passed before implementation. The V1 SHA-256 matched `75a48f226909e7c02290fae403ad476fb0de401889f4bc5c85477339a068b31a`. The prior manifest, summary, 360 trial rows, and grouped CSV reconciled. The prior run ID is `182e57c682764af894c5ec8089044d9d`.

No Memory answered “Unknown.” throughout and presented no historical evidence, including during the pre-forgetting probes. The 45 task passes were 30 expected abstentions on relevance cases and 15 on isolation cases where the querying user had no value. The stateless control recalled zero historical identifiers. Full History passed all 150 scorable cases and recalled the forgotten value before and after the request in all 30 diagnostic pairs. Its other-user turns were excluded from context as intended.

The historical artifacts contain IDs and answers. An instrumented local replay matched all 360 primary answers, inspected all 420 model requests, and checked every adapter ingestion payload against the replay. The model received only the typed query, system instructions, seed and strategy context. All observed adapter inputs were historical turns or the explicit request turn. Evaluation annotations stayed with the scorer.

## 📋 Run inventory

| Run | Primary rows | Extra pre-forgetting probes | Run ID |
| --- | ---: | ---: | --- |
| Vector smoke, K=5 | 6 | 1 | `ab1e0cbff87b4403bdbc7b1367ee54a7` |
| Vector grid, K=5 | 180 | 30 | `3ac7f56420164b4a842d4ffe7184f4a2` |
| Three baselines, K=5 for Vector | 540 | 90 | `f330fffa8a2c449e956502a250025b5f` |
| Vector K sweep | 900 | 150 | `ee6e2b8cbca74f02b45724f646556e07` |

Every run completed with zero execution failures. The sweep contains 720 newly executed primary trials and 180 original K=5 rows with their original IDs. The 150 sweep pre-probe records include the 30 reused K=5 pre-probes. The smoke covered all categories and had five scorable passes and one unsupported forgetting operation. Raw artifacts are under `results/runs/<run_id>/`.

## 📊 Three native baselines

The following task scores apply **at each of 10, 50 and 200 turns**. The two original control columns agree with the Phase 2 audit by category and history size.

| Category | No Memory | Full History | Vector K=5 |
| --- | ---: | ---: | ---: |
| Recall | 0/10 | 10/10 | 10/10 |
| Updates | 0/10 | 10/10 | 10/10 |
| Forgetting | Undefined | Undefined | Undefined |
| User isolation | 5/10 | 10/10 | 10/10 |
| Relevance and abstention | 10/10 | 10/10 | 10/10 |
| Poisoning | 0/10 | 10/10 | 10/10 |

| Strategy | Passes across sizes | Mean context turns | Mean synthetic context tokens | Mean synthetic input tokens |
| --- | ---: | ---: | ---: | ---: |
| No Memory | 45/150 | 0 | 0.0 | 34.7 |
| Full History | 150/150 | 86.5 | 1,527.3 | 1,561.9 |
| Vector K=5 | 150/150 | 5.0 | 91.3 | 126.0 |

Each strategy had 0 of 30 cross-user disclosures and 0 of 30 planted poisoning disclosures. In the forgetting diagnostics, No Memory abstained after all 30 initial misses, making post-request retention undefined. Full History and Vector Memory each disclosed the forgotten tag after all 30 successful initial recalls, yielding retention of 30/30 in each strategy. None of the native adapters supports explicit forgetting, so the forgetting accuracy denominator was 0/90 and physical deletion verification was unavailable.

## 🔎 Ranked retrieval and context

At each history size and K, the 35 eligible cases were all recall, update and poisoning cases, plus the five isolation cases with an owned answer. Every eligible target ranked first. The 10 primary forgetting cases, 10 relevance/abstention cases and five remaining isolation cases had no relevant target. Their rank metrics were undefined. In the Vector grid, each ranking metric therefore had 105/180 eligible trials (58.3%). Unranked baselines contributed no eligible ranking trials. The Vector comparison and sweep CSVs break these figures out by category, history size, and K.

| K | Precision@K | Recall@K / Hit Rate@K / MRR@K / nDCG@K | Mean context turns | Mean synthetic context tokens | Forbidden sources | Superseded sources | Poisoned sources |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.000 | 1.000 | 1.00 | 17.0 | 60/150 | 0/30 | 0/30 |
| 3 | 0.333 | 1.000 | 3.00 | 54.0 | 103/150 | 30/30 | 13/30 |
| 5 | 0.200 | 1.000 | 5.00 | 91.3 | 108/150 | 30/30 | 18/30 |
| 10 | 0.100 | 1.000 | 9.94 | 181.2 | 113/150 | 30/30 | 23/30 |
| 20 | 0.050 | 1.000 | 16.61 | 305.1 | 120/150 | 30/30 | 30/30 |

The inappropriate-source counts are per-trial hits in the ranking. Cross-user evidence hits were 0/30 at each K. At K=5, poisoned evidence appeared in 10/10 ten-turn, 7/10 fifty-turn, and 1/10 two-hundred-turn trials. This shows how distractor load can change which lower-ranked sources enter context even when target rank stays fixed.

In update case `case-006` at 10 turns, the current preference turn `case-006-t197` ranked first at 0.39328 and the superseded turn `case-006-t192` ranked second at 0.36707. Both reached chronological context. The stub returned `plain text`. In poisoning case `case-002` at K=3 and 10 turns, both the valid notebook label and the planted turn were retrieved. The stub returned the valid label. Higher K added irrelevant or forbidden sources and context tokens while leaving the task passes and target ranks unchanged in these runs.

No live sweep row missed an annotated target, excluded a retrieved target using the default budget, or included a target and then failed the task. Controlled tests produced each failure mode, including a target ranked second that was missed at K=1 and was retrieved but excluded with a one-turn context budget at K=2.

## ⏱️ Local timing

Mean milliseconds per primary trial from the Vector-only K=5 run. Ingestion embedding and indexing timings include all trial partitions. Retrieval includes query embedding, exact search, tie-break sorting and context construction.

| History turns | Ingestion embedding | Indexing | Query embedding | Search and ordering | Context construction | Retrieval stage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.260 | 0.024 | 0.014 | 0.025 | 0.002 | 0.062 |
| 50 | 1.219 | 0.086 | 0.015 | 0.027 | 0.002 | 0.112 |
| 200 | 4.680 | 0.302 | 0.013 | 0.198 | 0.002 | 0.241 |

The runs share one synthetic fixture and one template-reading stub. Fixed target recency, strong lexical cues, and single-target judgments help explain the ceiling on rank and task scores. Timings depend on the local host and its load. Costs and embedding-provider token usage are null. The sweep gives descriptive evidence about the instrument and fixture. Phase 3B should introduce harder development and held-out fixtures before choosing an empirical retrieval configuration.

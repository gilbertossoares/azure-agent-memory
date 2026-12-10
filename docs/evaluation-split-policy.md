# Evaluation split policy

## 📂 What each fixture is for

| Split | Use |
| --- | --- |
| V1 regression | Reproduce the experimental engine's existing answers, rankings, and metrics with the original local stub |
| V2 development | Debug retrieval, validate evidence and context handling, compare model or configuration candidates, and select hyperparameters before evaluation |
| V2 held-out | Final evaluation of a frozen empirical configuration. Structural validation and answer-free reports are permitted during development |

V2 offline runs use retrieval-only mode. The existing V1 stub stays available to V1 regressions. Controlled test doubles can verify V2 answer scoring against development cases or constructed evidence. Held-out task performance was left unmeasured in Phase 3B.

## 🔒 Freeze and execute

```mermaid
flowchart LR
    accTitle: Development and Held-Out Evaluation
    accDescr: Development outcomes guide configuration. A pinned configuration is submitted to held-out evaluation after review.
    dev["Development fixture"] --> iterate["Develop and validate"]
    iterate --> freeze["Record frozen configuration"]
    freeze --> final["Authorized held-out evaluation"]
    fixture["Frozen held-out checksum"] --> final
    final --> report["Report outcomes and coverage"]
```

Before a future empirical held-out run, record the fixture digest, evaluator version, embedding and generation provider versions, model identifiers, system prompt digest, K, context budget and ordering, seeds, scoring conventions, policy IDs, and handling of failures or retries. Choose those settings using the development fixture. Record any later configuration change as a new development decision, with a fresh reserved fixture if the prior held-out outcomes informed it.

The CLI checks the declared split even for a renamed fixture. Held-out benchmark execution requires `--allow-held-out`. The current implementation permits only retrieval-only execution for V2 and rejects held-out sweeps. Individual held-out case inspection is blocked by the CLI. The local files are readable by design. These safeguards support an evaluation protocol, and the fixture is public rather than access-controlled.

Run manifests record the split, metric version and execution mode. Summaries report denominators and unresolved outcomes. Report held-out performance only after an explicitly authorized empirical run. Keep any later performance measurements separate from the Phase 3B validation results.

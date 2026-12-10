# Azure Agent Memory Lab roadmap

The current priority is a technical blog and a small, reproducible demonstration of memory engineering and hyperpersonalization on Azure.

## Track A — Blog MVP

1. Completed the standalone Foundry Memory example and recorded the native Agents playground observation. [Foundry validation](foundry-memory-validation.md)
2. Validated the standalone Azure Cosmos DB Agent Memory Toolkit example, including linked Flask and FastAPI facts, scoped recall and selective deletion. [Cosmos validation](cosmos-memory-validation.md) · [Setup](cosmos-memory-mvp.md)
3. Added the Streamlit Memory Playground and Experiment Comparison pages. The five-strategy playground uses the [provisional K=5](phase-3d-retrieval-calibration-results.md). Its comparison page focuses on architecture and observed memory behavior. Live operation metrics appear only as per-interaction diagnostics. [Start the playground](../README.md#run-the-playground)
4. Publish the blog with the reproduced preference walkthrough and selected illustrative scenarios below. Keep the archived measurements available for research.

| Scenario | Reader-visible behavior |
| --- | --- |
| Recall | Apply a saved preference in a fresh session |
| Update | Use an updated preference when the history also contains the old value |
| Forget | Remove a synthetic preference where supported and verify the observable result |
| Isolation | Keep one synthetic user's preference out of a second user's view |
| Relevance | Abstain when the question lacks supporting memory |
| Poisoning | Inspect whether an untrusted note entered memory or affected the answer |

The six scenarios are illustrative. Reuse the existing category designs and keep demonstration text separate from the frozen benchmark fixtures. A prototype can run one scenario and one strategy at a time. Reuse the same answer generator across context-based strategies where practical, and identify provider-managed extraction or other steps separately in the comparison.

## Track B — Research benchmark, deferred

Preserve the frozen datasets, held-out controls, experimental runner, detailed retrieval metrics, cost accounting, statistical analysis plans, automated tests, and existing run artifacts. Keep the current project structure. Resume new dataset development, hyperparameter optimization, large-scale runs, adaptive retrieval, and academic evaluation after blog publication.

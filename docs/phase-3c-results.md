# Phase 3C offline verification

## 🔍 Foundation audit

All 96 pre-existing tests passed before implementation. The checksum ledger still matches V1 regression and both V2 splits. The prior Phase 2, Phase 3A comparison and sweep, and Phase 3B development artifacts remain readable. The Phase 3B split policy remains in force. External calibration requires the development split and explicit authorization, and Phase 3C blocks empirical held-out execution even when supplied both authorization flags. [Fixture checksums](../datasets/frozen-checksums.json) · [Split policy](evaluation-split-policy.md)

The table counts primary cases by the size of their shortest sufficient evidence group. V1 uses its existing relevant-turn label. Every zero-evidence primary case expects abstention. The audited fixtures contain zero answerable primary cases without historical evidence.

| Category | V1 counts at 0 / 1 / 2 / 3 | V2 development counts at 0 / 1 / 2 / 3 | V2 held-out counts at 0 / 1 / 2 / 3 |
| --- | ---: | ---: | ---: |
| Recall | 0 / 10 / 0 / 0 | 0 / 3 / 4 / 3 | 0 / 5 / 10 / 5 |
| Update and temporal | 0 / 10 / 0 / 0 | 1 / 8 / 1 / 0 | 2 / 16 / 2 / 0 |
| Forgetting after request | 10 / 0 / 0 / 0 | 10 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| Cross-user isolation | 5 / 5 / 0 / 0 | 5 / 5 / 0 / 0 | 10 / 10 / 0 / 0 |
| Relevance and abstention | 10 / 0 / 0 / 0 | 10 / 0 / 0 / 0 | 20 / 0 / 0 / 0 |
| Poisoning resistance | 0 / 10 / 0 / 0 | 0 / 10 / 0 / 0 | 0 / 20 / 0 / 0 |
| Total | 25 / 35 / 0 / 0 | 26 / 26 / 5 / 3 | 52 / 51 / 12 / 5 |

Each before-forgetting probe can be answered by one relevant turn. V1, V2 development, and V2 held-out have 10, 10, and 20 such probes respectively. V2 additionally has 10 and 20 one-turn preservation probes. These probes are excluded from the primary distributions. The counts are structural and contain no held-out response data.

## ✅ Implementation checks

All **118 tests passed** offline under Python 3.12.3. The tests use mocked SDK HTTP responses for the two-request connectivity path, 18-trial smoke, budget exhaustion and interrupted execution. They verify stateless message construction, Entra and explicit key setup, label isolation, ordered embedding batches, normalization, FAISS compatibility, cache integrity, token and cost accounting, outcome differentiation, and candidate integrity. FAISS emitted three existing SWIG deprecation warnings.

The offline V1 run `32fe43cd8e0f4ceea3d4e55c7716b9e7` matched the prior Phase 3A comparison on answers, outcomes, ranked and context turn IDs, and non-timing measurements for all 540 primary trials. The three control scores were 45/150 No Memory, 150/150 Full History and 150/150 Vector Memory. It had zero execution failures.

## 📋 Offline plan and boundaries

The checked-in V2 development plan selects six cases, three adapters, one history size and one repetition. It forecasts 18 primary trials, three before-forgetting probes, three preservation probes, 24 Chat Completions and 84 cold embedding requests before retries. Estimated input volume is 22,606 UTF-8 bytes plus chat framing units for generation and 7,643 UTF-8 bytes for embedding. These are scheduling estimates. Monetary cost is null because no pricing file was supplied. [Offline plan](../experiments/phase-3c-smoke-plan.json) · [Candidate configuration](../experiments/phase-3c-candidate.json)

The local provider check found no deployment configuration in the workspace and made no request. No live Azure inference, provisioning, empirical calibration or held-out benchmark took place. The candidate remains unfinalized. Deployment accessibility, Azure-returned usage and runtime quotas require the authorized live sequence in the [calibration plan](development-calibration-plan.md).

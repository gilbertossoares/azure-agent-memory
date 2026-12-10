# Progress

## ✅ Phase 0

- Inspected the empty workspace and established the package layout, Python 3.12 configuration, uv setup, license and environment template.
- Defined the experimental protocol and architecture.

## ✅ Phase 1

- Added domain, adapter capability and trial result schemas.
- Implemented seeded generation, isolated replay projections, validation, the CLI and automated tests.
- Generated the seed-42 fixture with 60 held-out cases.
- Verified the locked environment with Python 3.12.3 and uv 0.13.13. All 23 offline tests passed.
- Regenerated the reference JSON and confirmed a byte-for-byte match. Its SHA-256 is `75a48f226909e7c02290fae403ad476fb0de401889f4bc5c85477339a068b31a`.

## ✅ Phase 2

- Verified all 23 existing tests and regenerated V1 to a temporary file before implementation. The published checksum and fixture bytes matched.
- Implemented the deterministic scorer, local stub, native No Memory and Full History controls, isolated runner, paired forgetting probes, and run artifacts.
- Added benchmark and summary commands and documented the scoring rules, telemetry methods, and dataset backlog.
- Passed all 55 tests in the locked environment. Both six-category smoke runs finished with zero execution failures.
- Verified local stub run `182e57c682764af894c5ec8089044d9d` with 360 primary trials, 60 pre-forgetting probes, and zero execution failures. No Memory had 30 inconclusive forgetting trials, and Full History had 30 unsupported forgetting trials. The forgetting denominator was 0 of 60.
- Verified that saved JSONL and CSV trial counts agree and that the summary command matches the persisted JSON.

## ✅ Phase 3A

- Audited the Phase 2 full-grid artifacts. An instrumented replay matched all primary answers and checked all 420 model inputs and the adapter ingestion boundary.
- Preserved the V1 checksum and verified that the previous run manifest, summary and all 360 rows still load.
- Verified FAISS CPU 1.13.2 on Python 3.12.3 and macOS arm64. Passed all 76 tests. FAISS emitted three SWIG deprecation warnings on import.
- Ran the six-case Vector smoke test, the 180-trial Vector grid, 540-trial native comparison, and 900-row K sweep, with zero execution failures. The sweep reused 180 K=5 rows.
- Recorded [audit findings, run IDs and retrieval results](phase-3a-results.md).

## ✅ Phase 3B

- Audited the 76 existing tests, frozen V1 checksum, and earlier artifacts before implementation.
- Generated and independently pinned V2 development and held-out fixtures. Verified the 60/120 split, zero overlap on instance-level checks, and reported shared structural patterns.
- Added evidence groups, temporal judgments, independent preservation probes, explicit evidence exposure, and retrieval-only V2 reporting. All 96 tests passed.
- Reproduced 540 V1 comparison rows with unchanged task and retrieval observations. Ran 18 standard and six one-turn-context development smoke trials, all with zero execution failures. Held-out execution was limited to structural validation.
- Published [dataset design](dataset-v2-design.md), [validation](dataset-v2-validation.md), [split policy](evaluation-split-policy.md), and [Phase 3B results](phase-3b-results.md).

## ✅ Phase 3C

- Audited all frozen checksums, previous artifacts, and evidence-count distributions without running held-out trials.
- Integrated independent Azure generation and embedding providers with Entra or explicit key authentication, offline checks, metering, optional caching and pricing, bounded budgets, and a configuration candidate workflow.
- Passed all 118 offline tests and reproduced 540 V1 comparison rows. Saved the V2 development smoke plan and candidate. No external inference or Azure provisioning occurred.
- Published [Phase 3C verification](phase-3c-results.md), [Azure setup](azure-setup.md), [provider settings](provider-configuration.md), [cost accounting](cost-accounting.md), and [development calibration](development-calibration-plan.md).

## ✅ Phase 3D

- Verified the authorized V2 development run `55f889a33bc447f0b7d8e123e4623498`. It produced 18 primary rows and six additional probes with 108 successful provider attempts, zero retries and zero execution failures.
- Reconciled all generation and embedding usage with the attempt ledger, re-scored all 24 responses offline, and compared semantic retrieval with the matched 10-turn lexical slice.
- No Memory scored 1/5, Full History 5/5, and semantic Vector Memory 5/5 on eligible primary tasks. Forgetting remained ineligible for all three native strategies. Vector Memory reduced observed generation input tokens by 33.3% relative to Full History across primary trials and probes.
- Published the [empirical smoke-test report](phase-3d-smoke-results.md). The analysis made no new requests and left the candidate unfrozen.

## ✅ Phase 3D.2 bounded retrieval calibration

- Prepared a matched, retrieval-only K=3 and K=5 comparison across all 60 V2 development cases and three history sizes. The planned 360 primary results share 180 physical primary trials.
- Verified all three frozen fixture checksums and the previous empirical usage ledger. The offline plan forecasts 19,757 logical embeddings, 1,055 cold batched requests and about 426,000 embedding tokens, with zero generation requests.
- Passed all 127 tests in the locked offline environment. FAISS emitted three existing SWIG deprecation warnings.
- Published the [calibration design and selection rule](phase-3d-retrieval-calibration-plan.md). Reviewed the completed run `e21315b42ea74d2db1b3e2f5177069f2`, which used 1,055 successful embedding requests and 397,949 provider-reported embedding tokens.
- Retained K=5 provisionally after K=3 lost complete evidence in 15 eligible comparisons. The candidate remains unfrozen. [Calibration results](phase-3d-retrieval-calibration-results.md)

## ⏭️ Blog MVP

- Prioritize a six-scenario Streamlit demo covering five strategies. Preserve the research benchmark and resume its expansion after blog publication. [Roadmap](blog-mvp-roadmap.md)
- Verified the completed standalone Foundry Memory run for preference consolidation, synthetic user isolation, item deletion, and scope cleanup. Recorded the operator's separate native Agents playground observation. [Foundry validation](foundry-memory-validation.md)
- Verified the Cosmos DB Toolkit example's linked preference facts, deletion behavior, and scoped cleanup. [Cosmos validation](cosmos-memory-validation.md)
- Added the five-strategy Streamlit playground and an architectural comparison grounded in the standalone demos. [Walkthrough](../README.md#walk-through-flask-to-fastapi)

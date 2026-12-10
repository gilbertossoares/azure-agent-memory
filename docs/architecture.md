# Architecture

## 🧱 Data flow

```mermaid
flowchart LR
    accTitle: Dataset and Benchmark Boundaries
    accDescr: The benchmark gives strategies typed history and held-out queries. Evaluation labels flow directly to scoring.
    dataset["Versioned synthetic dataset"] --> replay["Historical turns"]
    dataset --> query["Held-out query"]
    dataset --> labels["Expected behavior and evidence"]
    replay --> strategy["Strategy adapter"]
    query --> strategy
    strategy -->|Context| model["Shared generation client"]
    strategy -.->|Managed answer path| scoring["Scoring"]
    model --> scoring
    labels --> scoring
    scoring --> results["Results and reporting"]
```

Pydantic defines the data boundary. A turn carries a user ID, session ID, position, and a user–assistant message pair. The ranked evidence IDs used by scoring refer to turns that were already present in the input. The holdout has a separate type and session. Its question reaches the answering path after ingestion. Its expected behavior, forbidden values, and evidence annotations go only to the evaluator. Answer values can naturally appear as facts in past conversations.

Dataset generation and validation live in `generator.py` and `dataset.py`. Schemas live in `models.py`. `adapters.py` defines strategy operations and capabilities. The engine lives in `runner.py`, the model boundary and stub in `execution.py`, scoring in `scoring.py`, and persistence in `reporting.py`. The scorer receives annotations after answering. `ModelInput` holds only the instruction, query, context, and seed. The stub parses supported statements in supplied context, including the latest stated note format, and abstains when it finds no value. The Vector Memory baseline uses FAISS CPU and NumPy. The Azure API clients use the OpenAI and Azure Identity SDKs. MLflow, Pandas and Streamlit remain planned dependencies.

## 🔌 Adapter lifecycle

The runner initializes an adapter with a fresh trial namespace, replays historical turns in position order, checks readiness where observable, and resolves the held-out query. It collects adapter and generation telemetry, then resets the scope even if a step fails. The run and trial IDs are unique even when an identical case is repeated. Each trial gives its primary and pre-forgetting branches separate namespaces and adapter instances. The request seed comes from the configured seed, case, history size and repetition, so strategies receive the same seed for paired comparisons. A strategy can store multiple users in that namespace for the isolation test. Storage and reads remain scoped by user identity within it. Full History indexes original turns by owner within each trial and preserves their chronology and role metadata. Its budget rejects over-limit context with a recorded error. No Memory discards every ingested turn.

An adapter can expose raw historical turns or consolidated excerpts for the shared generation client. Managed agents can return a final answer directly. Both paths can return mapped, ranked source turn IDs when available. An observed empty ranking is an empty tuple. An opaque ranking is null. Capabilities identify the execution path, explicit forgetting support, readiness visibility, and ranked evidence visibility. A forget receipt records the operation status, while the evaluator measures whether the forgotten value is still recoverable.

Native mode uses a strategy's documented behavior with the same trial and identity boundaries. Application mode can add named, versioned controls such as deletion filters or provenance checks. The runner records the policy mode and applied policy IDs with each result. Results carry the dataset digest, case and run identities, strategy, history size, outcome status, metrics and optional diagnostics. The native controls have no explicit forget operation. Their post-request branch replays the request as dialogue. Both branches receive a read-only query, and neither probe answer is fed back into ingestion. An explicit operation in a future adapter will consume the request once. A managed service that writes automatically during queries will require an isolated probe branch or a verified read-only endpoint, and its behavior must be recorded.

Each run opens a manifest before trial execution and finalizes it after writing the JSONL, summary and CSV. The manifest records model and dependency provenance, dataset checksum, configuration, and Git status when available. Rows record named stage durations and errors, including cleanup failures. Context turn IDs expose the supplied evidence on the local controls. The ranked ID field remains null when no ranking occurred.

## 🔎 Vector Memory

```mermaid
flowchart LR
    accTitle: Vector Memory Evidence Flow
    accDescr: Historical text is indexed per trial and user. The raw ranking and evidence presented to the model remain independently observable.
    history["Historical turns"] --> user_index["Per-user FAISS index"]
    query["Held-out query text"] --> search["Exact inner-product search"]
    user_index --> search
    search --> ranked["Ranked evidence and scores"]
    ranked --> budget["Apply context turn budget"]
    budget --> ordered["Chronological original turns"]
    ordered --> model["Local stub model"]
    ranked --> evaluation["Retrieval audit and metrics"]
    ordered --> evaluation
    annotations["Held-out annotations"] --> evaluation
```

`embeddings.py` defines single and batch embedding, dimension, version, normalization, provenance and optional token usage. The local provider case-folds and NFKC-normalizes text, hashes unigram and consecutive bigram counts with BLAKE2b into a configurable float32 array, and applies L2 normalization. A tokenless input returns a zero vector. It embeds the historical user and assistant text together and embeds the actual held-out query separately. Prompt text and evaluation annotations stay outside the embedding input.

`vector_memory.py` creates a fresh in-memory flat index for each user in the trial or probe. FAISS offsets map to append-only original turns with user, session, order and role metadata. Timestamp is null for V1. Search scores the querying user's complete partition. Sorting by score with position and turn ID as tie-breakers makes cutoff ties deterministic. Context selection keeps the highest-ranked turns that fit the turn budget, then orders those turns chronologically. The artifact preserves original ranks, scores and excluded IDs. No summary, conflict resolver, reranker or poisoning filter participates.

The pinned CPU wheel, FAISS 1.13.2, provides an Apple Silicon wheel compatible with CPython 3.12. The lockfile resolves NumPy 2.5.5. Import, index construction, insertion, and exact search were verified on Python 3.12.3 and macOS 27.2.1 arm64. FAISS exposes vector removal, while the native adapter has no semantic forget operation or storage-deletion verification. [FAISS CPU package files](https://pypi.org/project/faiss-cpu/1.13.2/#files) · [FAISS flat-index operations](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

Phase 3A writes artifact schema version 2. Unversioned Phase 2 rows and manifests load as version 1 with optional new fields absent. Sweep reuse verifies dataset, trial selection, configuration, model and environment provenance. Copied rows retain the source run and trial IDs.

## 🧩 V2 fixture and scoring boundary

`dataset_v2.py` validates independently versioned episodes and projects full histories at each size. Curated scenario libraries live in `generator_v2.py`. `fixtures.py` dispatches versions and reports answer-free validation statistics. V1 keeps its original generator and semantic validation.

Only replayed `Turn` objects and a typed `Query` reach the strategy. Optional source metadata records where a historical message came from. The scorer alone reads required groups, evidence taxonomy, source trust, temporal validity and acceptable answers. `evaluation_v2.py` measures completeness and inappropriate evidence separately for ranking and context. The runner replays the preservation query in its own namespace after the forget request. Future managed adapters need an equivalent read-only or isolated branch.

V2 writes artifact schema version 3 and metric schema version 2 with the declared split. The offline default skips task generation on V2. Controlled executors can exercise answer scoring on development cases at the runner boundary. Previous artifacts retain their original schemas and the reader supplies defaults for missing optional fields.

## ☁️ Azure provider path

`azure_providers.py` implements the existing model and embedding contracts. It constructs stateless Chat Completions from the system prompt, historical context and current query. The semantic embedding provider converts Azure vectors for the native FAISS control. Neither contract receives case annotations, scored answers or relevance labels. The optional embedding cache holds exact text-to-vector computations. Trial and user isolation stay in the adapters and runner.

`provider_runtime.py` schedules and meters inference attempts, applies retry and budget limits, and estimates cost only from supplied price metadata. `calibration.py` generates an offline execution plan, checks configuration, and prepares or verifies candidate and finalized configuration records. External reports use artifact version 4. V2 Azure generation uses metric version 3, and previous artifact versions remain readable.

## 🛠️ Cloud integration prerequisites

Before implementing the Azure adapters, verify each relevant API and SDK version against current official documentation. Record API stability, authentication, memory readiness, delete semantics, available telemetry, and deployment constraints in the adapter documentation. Gate resource provisioning and model calls behind explicit execution. Pin preview versions where used.

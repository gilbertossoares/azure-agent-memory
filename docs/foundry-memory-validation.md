# Foundry Memory live validation

The standalone demo completed on December 9, 2026. Microsoft Foundry extracted a Flask preference, consolidated it into a FastAPI preference under the same memory ID, and kept a second user's Django preference in a separate scope. The service acknowledged direct deletion of the FastAPI item, the next retrieval returned an empty list, and both synthetic scope deletions were acknowledged. The original `foundry-memory-demo-v4.log` is a local operator artifact.

## Standalone Memory Store API

| Setting | Recorded value |
| --- | --- |
| Memory Store | Dedicated blog demo store |
| Authentication | Azure CLI via `AzureCliCredential` |
| Foundry REST API | `v1` |
| Chat processing | `gpt-4.1-mini`, model version `2025-04-14` |
| Embedding processing | `text-embedding-3-small`, deployment metadata version `1` |
| Memory options | User profile, chat summary, and procedural memory enabled. Store default TTL was `0`. |

| Check | Log evidence |
| --- | --- |
| Initial preference | Fresh scope retrieval returned a `user_profile` item whose content stated that the user preferred Flask. |
| Consolidation | A second retrieval and the inventory returned the original memory ID. The record explicitly said the user preferred FastAPI instead of Flask. The Flask mention is historical context in the updated statement. |
| User isolation | Fresh retrieval in the second scope returned its own Django `user_profile` item with a different ID. The response contained neither of the first user's preferences. |
| Direct deletion | The service returned `deleted: true` for the first user's memory item. A fresh search of that scope returned `memories: []`. |
| Scope cleanup | The service returned `deleted: true` for each synthetic scope. |
| Behavioral forgetting | `null`. The demo exercised item and scope APIs and did not run a subsequent answer-generation probe. |

These checks cover the synthetic scopes exercised in one run. The log verifies observable retrieval and the service's deletion receipts. It provides no storage-level erasure evidence.

## Provider usage and latency

| Standalone operation | Input | Cached input | Output | Embeddings | Total reported | Wall-clock latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extract Flask | 2,440 | 2,176 | 56 | 24 | 2,520 | 3.51 s |
| Consolidate FastAPI | 3,952 | 3,456 | 117 | 26 | 4,095 | 6.95 s |
| Extract Django in second scope | 2,440 | 2,176 | 56 | 24 | 2,520 | 3.45 s |
| Four fresh retrievals combined | 0 | 0 | 0 | 0 | 0 | 0.75–1.35 s each |
| **Reported total** | **8,832** | **7,808** | **229** | **74** | **9,135** | |

Cached input is included in the input column. Reasoning tokens were zero wherever reported. The four retrieval calls explicitly reported zero usage. Store metadata, item inventory, direct deletion and scope cleanup had `null` usage. The update wall-clock times include polling. This run's telemetry describes these operations only.

## Native Foundry Agents playground

The operator separately observed the native Foundry Agents playground persist a consolidated `user_profile` memory. The standalone API log supplies the evidence and usage in the sections above. The Playground observation establishes native persistence in the operator's session. Its exact prompts, scope, memory ID, and usage were not provided.

To reproduce the native path for the blog, attach the Memory Search tool to a prompt agent with a test memory store and an isolated synthetic scope. In the Agents playground, give a preference, update it in a later turn, and allow the configured memory update delay before inspecting the stored profile. A separate conversation in the same scope can demonstrate cross-session recall. Record that outcome separately if it is exercised. [Foundry Memory agent tool](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/memory-usage#use-memories-via-an-agent-tool) · [Foundry Agents playground](https://learn.microsoft.com/en-us/azure/foundry/concepts/concept-playgrounds#agents-playground)

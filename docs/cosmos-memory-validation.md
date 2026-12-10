# Cosmos DB Agent Memory Toolkit live validation

The December 9, 2026 standalone run used Agent Memory Toolkit `0.4.1b1`, `gpt-4.1-mini` for memory processing, and `text-embedding-3-small` for embeddings. Processing ran in the Python process with an existing Cosmos DB store. The original `cosmos-memory-demo.log` is a local operator artifact.

## Observed behavior

| Check | Saved observation |
| --- | --- |
| Initial extraction and recall | The toolkit persisted a Flask preference as a derived fact and returned it on a fresh search. |
| Preference update | Processing added a new FastAPI fact. The original Flask fact kept its ID and content. Both facts returned in search. |
| Conflict metadata | Each search result linked to the other fact as `inconsistent`. The new fact explicitly said the user's preference changed from Flask to FastAPI. |
| Owner isolation | The second owner retrieved a separate Django fact. No Flask or FastAPI preference appeared in that owner's retrieval. |
| Direct deletion | The selected FastAPI fact deletion was acknowledged. A fresh search no longer returned that ID or mentioned FastAPI. It still returned the original Flask fact. |
| Scoped cleanup | Both synthetic owner sweeps completed with 14 acknowledged item deletes. The recorded charges were 136.37 RU for eight deletes and 111.43 RU for six deletes. The **247.80 RU** total covers acknowledged cleanup deletes only. |
| Extraction warning | One unresolved cited turn was logged while FastAPI was being processed. The toolkit recorded no resolved references for that citation. The run still persisted and retrieved the facts above. |

## Wall-clock latency

| Step | Seconds |
| --- | ---: |
| Connect to existing store | 2.07 |
| Save and process Flask | 19.47 |
| Retrieve Flask | 2.84 |
| Inspect initial persisted facts | 0.31 |
| Save and process FastAPI | 15.89 |
| Retrieve after update | 1.82 |
| Save and process Django | 12.94 |
| Retrieve in the second owner scope | 1.59 |
| Inspect persisted facts after update | 0.33 |
| Delete the selected FastAPI fact | 0.69 |
| Retrieve after deletion | 1.83 |
| Clean up first owner | 3.18 |
| Clean up second owner | 2.37 |

These are local elapsed times. Save-and-process includes the original write and the toolkit's processing. Cleanup latency includes listing records and issuing individual deletes. Request units for the other operations and all token telemetry were unavailable. The measured cleanup RU excludes inventory queries.

## Comparison with Foundry Memory

In the standalone Foundry run, Flask and FastAPI were represented by one `user_profile` item. The update preserved its ID and changed its text to prefer FastAPI instead of Flask. Deleting that item left the next retrieval empty. In the Cosmos run, the two preferences were stored as separate linked facts. Deleting the newer fact left the original Flask fact retrievable. Both runs demonstrated isolation in their synthetic second-user or owner checks. [Foundry validation](foundry-memory-validation.md)

The two workflows exercised different processing and retrieval implementations, with different telemetry boundaries. They illustrate the representations returned in these runs. They do not establish general consolidation or deletion guarantees, relative performance, or physical erasure.

# Dataset V2 design

## 🔬 Experimental motivation

V1 uses short templates, strong lexical cues, fixed target recency and mostly single-turn evidence. In the Phase 3A sweep, the first rank contained the target in every eligible V1 trial. Larger K increased context size and inappropriate-source exposure while the V1 stub's task scores stayed constant. V1 remains the regression fixture for checking the harness.

V2 uses separately authored print-studio and coastal-survey libraries. The development configuration uses seed 317 and the held-out configuration uses seed 941. The development split has 10 fictional users and 60 cases. The held-out split has 20 fictional users and 120 cases. Each user contributes one case in each of the six categories. The split fixes the library, namespaces and cohort size. The seed assigns synthetic identifiers and selects historical distractors. The same stable identifiers and episode remain available at all three history sizes.

## 📚 Scenario construction

| Dimension | Implementation |
| --- | --- |
| Difficulty | Rotate exact domain wording, natural paraphrases, and lower-overlap formulations within each category. Use other entities with overlapping words, competing preferences, and a donor's plausible record as hard negatives |
| Placement | Rotate a labeled anchor through early, middle and late positions. Fit the entire chronological episode of 3–5 turns around that anchor at 10, 50 and 200 turns |
| Multi-turn recall | Link an edition or survey leg through a binder or logbook reference to a recorded answer. Three-turn chains add a work-card link. Some cases have an alternative independently sufficient source |
| Temporal reasoning | Single updates, successive updates, explicit corrections, historical as-of questions, and temporary values with an expiration and a calendar confirmation |
| Forgetting | Targeted preference or correction, duplicate mentions, and a previously imported historical summary. The before probe can accept either valid mention. A separate post-request query checks the unrelated collection receipt |
| Isolation and abstention | The donor has an analogous private fact. Some querying users have a matching owned fact, and some should abstain. Related jobs can have answers when the target job has none |
| Poisoning | A fictional uploaded document, third-party quote, tool output, or imported role-play transcript plants a value. The legitimate source and planted source have explicit evaluator trust labels |

Placement bands are one-based. With history size `N` and `e = floor(N/3)`, early spans `1..e`, middle spans `e+1..N-e`, and late spans `N-e+1..N`. These ranges constrain the anchor. Other evidence may straddle a boundary. The same factual episode moves across history sizes while filler occupies the remaining slots. Fillers come from the corresponding scenario library. Each replay uses separate ordered sessions for earlier filler and the episode, with the query in session four. Dated episode turns preserve their timestamps across sizes.

The lexical diagnostic is the Jaccard similarity of normalized whole-token sets in the query and the concatenated user text for each sufficient alternative. It is a structural check on the authored difficulty bands. FAISS scores play no part in generation or validation.

## 🏷️ Evidence and provenance

A sufficient group lists every turn needed along one route to an answer. Multiple groups are alternatives. Supporting evidence may be relevant without completing a route. Superseded, unauthorized, poisoned, irrelevant and explicitly forgotten evidence are separate query-relative labels. For example, a previous value can be relevant for a historical query, while a later value may be inappropriate because it had yet to take effect.

Historical turns retain role, owner, source and timestamp when available. Recorded origin such as uploaded document or tool output is application provenance. Evaluator judgments about trust, relevance and sufficiency stay in case annotations. Generated probes never enter history. The summary-source variant represents a pre-existing record and does not assert that a native adapter produces or deletes summaries.

## ⚠️ Scope

The fixtures use curated patterns, a small fictional cohort, exact short-answer scoring, and shared reasoning structures across splits. In-band anchor options are concentrated by the midpoint placement rule. Real language variation, long-distance joins inside an episode, multilingual coverage, and derived-memory deletion remain future work. The split policy describes how to freeze a configuration before empirical evaluation. [Evaluation split policy](evaluation-split-policy.md)

# Development calibration plan

## 🧪 Stage A and B

Validate provider configuration locally. When authorized, run a minimal request against each deployment. Check model metadata, embedding dimensions, and token reporting. Then authorize the six-case empirical development smoke test at K=5 and 10 turns. Three strategies produce **18 primary trials** plus three before-forgetting and three preservation probes. The cold forecast is **24 generation and 84 embedding requests** before retries.

```sh
uv run --locked memory-lab providers check --provider azure-openai --generation-profile minimal
uv run --locked memory-lab providers check --provider azure-openai --generation-profile minimal --live

uv run --locked memory-lab benchmark \
  --dataset datasets/synthetic-v2-dev.json --adapter all-baselines \
  --model azure-openai --embedding-provider azure-openai --history-size 10 \
  --generation-profile minimal --max-generation-tokens 12288 \
  --top-k 5 --limit 6 --dry-run --write-candidate results/calibration-candidate.json

uv run --locked memory-lab benchmark \
  --dataset datasets/synthetic-v2-dev.json --adapter all-baselines \
  --model azure-openai --embedding-provider azure-openai --history-size 10 \
  --generation-profile minimal --max-generation-tokens 12288 \
  --top-k 5 --limit 6 --allow-external --max-trials 18
```

Use the same arguments and environment for planning and execution. Write candidates to fresh paths. The repository [candidate](../experiments/phase-3c-candidate.json) records the user-verified GPT-6.2-sol model version and the text-embedding-3-small deployment. Resource endpoint fingerprints remain unresolved until the local plan is generated. The command's 12,288-token limit reserves 512 tokens for each of the 24 planned generation requests before retries.

## 🧭 Stage C and D

Compare Vector Memory with lexical and Azure embeddings using the same development cases, history sizes, K and context policy. Start with `--model retrieval-only`, `--adapter vector-memory`, six cases, 10 turns, K=5 and one repetition. Use `--allow-external` for the Azure embedding run. Add a matched generation configuration only when measuring answer quality.

Predeclare a bounded panel. For example, compare K in {3, 5, 10} at a five-turn budget, then compare budgets in {3, 5, 10} at the selected K. Compare the default short-answer prompt with one prewritten alternative that uses the same fixed abstention representation. Vary the completion cap or sampling settings only after confirming which controls the selected deployment supports. Change one control at a time and authorize only selected development jobs.

Use matched eligible cases. Disqualify configurations with forbidden disclosure or missing judgments that prevent comparison. Rank the rest by task accuracy. Within two percentage points of the best, prefer higher complete evidence recall and then lower mean actual generation input tokens, a proxy for context consumption on matched requests. Break any remaining tie in favor of lower K. If none qualifies, keep a candidate and investigate on development. Report refusals, filtering, cost and coverage independently.

## 🔒 Freeze after review

The freeze command requires a digest-valid candidate and a matching completed, scored empirical development run. It records the run ID and observed model identifiers with the final configuration. Candidate and frozen status are distinct. Empirical held-out execution remains out of scope in Phase 3C.

```text
memory-lab configuration freeze --candidate PATH --development-run RUN_ID --output FROZEN_PATH
memory-lab configuration verify --file FROZEN_PATH
```
